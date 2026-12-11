from time import sleep

import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()

class ChatBot():
    def __init__(self):
        self.TERMINATE_COMMAND = "q"
        self.llm = OpenAI(
            api_key=os.getenv('LLM_API_KEY'),
            base_url=os.getenv('BASE_URL')
        )

        self.messagesHistory = [
            {
                "role": "system",  # user, system and assistent
                "content": '''You are a helpful assistant. your name is Iposhka_bot.
                Introduce yourself in the first message. give short and helpful answers.''',
            }
        ]

        self.total_tokens = 0

    def bot(self, message):
        self.messagesHistory.append({
            "role": "user",  # user, system and assistent
            "content": message,
        })
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.messagesHistory,
            stream=True
        )

        response_text = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    sleep(0.05)
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens

        print()
        self.messagesHistory.append({
            'role': 'assistant',
            'content': response_text,
        })

    def chat(self):
        while True:
            user_input = input('Ask something: (type "' + self.TERMINATE_COMMAND + '" for terminate): ').strip().lower()
            if user_input == self.TERMINATE_COMMAND:
                break
            bot_answer = self.bot(user_input)
            print(bot_answer)

    def report(self):
        for message in self.messagesHistory:
            print(message)
        print(f'Consumed tokens: {self.total_tokens}')

def main():
    bot = ChatBot()
    bot.chat()
    bot.report()

if __name__ == '__main__':
    main()