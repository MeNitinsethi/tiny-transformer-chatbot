DIALOGUES=[
 ("hello","hi there friend"),("hi","hello how are you"),("how are you","i am fine thank you"),
 ("what is your name","my name is tiny bot"),("who are you","i am a tiny chatbot"),
 ("good morning","good morning to you"),("good night","good night sleep well"),
 ("thank you","you are welcome"),("bye","goodbye see you soon"),
 ("what can you do","i can chat and learn"),("tell me a joke","the cat sat on the mat"),
 ("are you a robot","yes i am a small robot"),("i am sad","i am sorry be strong"),
 ("i am happy","that is great news"),("help me","sure i will help you"),
 ("what is ai","ai learns patterns from data"),("good","very good"),("yes","okay great"),
 ("no","okay no problem"),("please","of course"),
]
def format_dialogue(user,bot): return f"user: {user}\nbot: {bot}\n"
CORPUS="".join(format_dialogue(u,b) for u,b in DIALOGUES)*14
