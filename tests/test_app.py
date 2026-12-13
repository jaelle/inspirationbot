import unittest
from inspirationbot.app import create_app
from inspirationbot.model import Generator


class FakeGenerator:
    genres={'fantasy':'Fantasy','mystery':'Mystery'}
    description='Test generator'
    def __init__(self): self.calls=[]
    def generate(self,prompt,**kwargs):
        self.calls.append((prompt,kwargs))
        return ['A new adventure.']*kwargs['num_sequences']


class AppTests(unittest.TestCase):
    def setUp(self):
        self.engine=FakeGenerator(); self.app=create_app(self.engine);self.app.testing=True;self.client=self.app.test_client()

    def test_get_does_not_generate(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.engine.calls,[])

    def test_one_result_and_selected_genre_persist(self):
        response=self.client.post('/',data={'prompt':'A traveler 🌎','genre':'fantasy','num_sequences':'1','length':'32'})
        self.assertEqual(response.status_code,200)
        text=response.get_data(as_text=True)
        self.assertIn('value="fantasy" selected',text)
        self.assertIn('id="sequence0"',text);self.assertNotIn('id="sequence1"',text)
        self.assertEqual(self.engine.calls[0][1],{'genre':'fantasy','max_new_tokens':32,'num_sequences':1})

    def test_invalid_requests_do_not_invoke_model(self):
        for updates in [{'prompt':''},{'prompt':'x'*2001},{'length':'abc'},{'length':'5000'},{'num_sequences':'0'},{'genre':'unknown'}]:
            data={'prompt':'A traveler','genre':'fantasy','length':'32','num_sequences':'3'};data.update(updates)
            self.assertEqual(self.client.post('/',data=data).status_code,400)
        self.assertEqual(self.engine.calls,[])

    def test_prompt_is_escaped_and_preserved(self):
        response=self.client.post('/',data={'prompt':'</textarea><script>alert(1)</script>','genre':'fantasy','length':'32','num_sequences':'3'})
        self.assertIn('&lt;script&gt;',response.get_data(as_text=True))
        self.assertNotIn('<script>alert(1)',response.get_data(as_text=True))

    def test_load_failure_is_recoverable(self):
        def fail(*args,**kwargs):raise OSError('missing checkpoint')
        self.engine.generate=fail
        with self.assertLogs(self.app.logger,level='ERROR'):
            response=self.client.post('/',data={'prompt':'A traveler','genre':'fantasy'})
        self.assertEqual(response.status_code,503)
        self.assertIn('model could not run',response.get_data(as_text=True))

    def test_model_validates_before_loading(self):
        engine=Generator()
        with self.assertRaises(ValueError):engine.generate('')
        with self.assertRaises(ValueError):engine.generate('A prompt',num_sequences=0)
        self.assertIsNone(engine.model)
