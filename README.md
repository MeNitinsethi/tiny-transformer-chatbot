# Tiny Transformer Chatbot (Project 30)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/tiny-transformer-chatbot/blob/main/notebook.ipynb)

## The layman story
A shop assistant learns by hearing the same kinds of questions and answers again and again. This chatbot learns the same way: it reads tiny dialogues written for this project, character by character, and learns that after "user: hello" the reply usually begins "bot: hi". It is a real transformer trained from scratch in NumPy, small enough to inspect completely.

**Why is it used?** Chatbots, support assistants and tutoring tools all rest on next-token prediction over dialogue. The tiny version shows the full loop — corpus formatting, training, perplexity, prompted generation, a chat interface — without hiding behind an API.

**Where else is it usable?** FAQ assistants on small devices, dialogue data quality checks, teaching demonstrations, and as a baseline before adopting a large hosted model.

**How Nitin can explain he worked on it:** "I trained a character-level transformer chatbot from scratch in NumPy on a dialogue corpus I wrote, with manual backpropagation, a perplexity report, and a command-line chat loop that prompts the model with the user turn and samples the bot reply until a newline."

## Architecture
- Dialogue corpus formatted as `user: ...\nbot: ...\n` turns.
- Same transparent one-block causal transformer family as Project 26, adapted here for dialogue: prompt construction, reply extraction, stopping at newline.
- `src/chat.py`: interactive CLI (`python src/chat.py`) plus a non-interactive demo mode.

## Run it
```bash
pip install -r requirements.txt
python src/demo.py
python src/chat.py --demo
python -m unittest discover -s tests -v
```
Offline, no paid APIs, standard library plus NumPy only. Expectations are honest: a model this small memorises patterns and produces short plausible replies; it is a teaching artifact, not a production assistant.

## Inspiration credit
Topic inspired by the Instagram @jaggs.hq "30 AI Projects" list, credited as reference only. All code and dialogue text are original; no third-party code was copied.
