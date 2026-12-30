import os,sys,unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from dialogue import CORPUS,DIALOGUES,format_dialogue
from model import CharTokenizer,TinyTransformer
from chatbot import Chatbot
class TestChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bot=Chatbot(steps=300)
    def test_corpus_format(self): self.assertTrue(format_dialogue("hi","hello").startswith("user: hi\nbot:"))
    def test_dialogue_count(self): self.assertGreaterEqual(len(DIALOGUES),15)
    def test_tokenizer_covers_corpus(self):
        tok=CharTokenizer(CORPUS); self.assertEqual(tok.decode(tok.encode(CORPUS[:50])),CORPUS[:50])
    def test_training_reduces_loss(self): self.assertLess(self.bot.history[-1][1],self.bot.history[0][1])
    def test_perplexity_finite_and_reasonable(self):
        p=self.bot.perplexity(); self.assertTrue(1.0<p<50.0)
    def test_reply_is_nonempty_string(self):
        r=self.bot.reply("hello"); self.assertIsInstance(r,str); self.assertTrue(len(r)>0)
    def test_reply_has_no_newline(self): self.assertNotIn("\n",self.bot.reply("hi"))
    def test_forward_shape(self):
        logits,_=self.bot.model.forward(self.bot.data[:12]); self.assertEqual(logits.shape[0],12)
if __name__=="__main__": unittest.main()
