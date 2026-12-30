import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from chatbot import Chatbot
def main(steps=600):
    bot=Chatbot(steps=steps)
    print("training history:",[(s,round(v,4)) for s,v in bot.history])
    for s,v in bot.history: print(f"step {s:4d} loss {v:.4f} "+"#"*max(1,int(v*14)))
    print(f"perplexity={bot.perplexity():.2f} parameters={bot.model.parameter_count()}")
    for q in ["hello","how are you","thank you","bye","what is ai"]:
        print(f"user: {q}\nbot: {bot.reply(q)}")
    return bot
if __name__=="__main__": main()
