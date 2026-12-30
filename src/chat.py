import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from chatbot import Chatbot
def main():
    bot=Chatbot(steps=600); print(f"tiny bot ready (perplexity {bot.perplexity():.2f}). Type bye to exit.")
    if "--demo" in sys.argv:
        for q in ["hello","how are you","bye"]: print(f"user: {q}\nbot: {bot.reply(q)}")
        return
    while True:
        try: q=input("user: ").strip()
        except EOFError: break
        if q.lower() in {"bye","exit","quit"}: print("bot: goodbye see you soon"); break
        print("bot:",bot.reply(q))
if __name__=="__main__": main()
