import dotenv
import os
from openai import OpenAI
from constants import SYSTEM_PROMPT_SENTIMENT_BOT, TERMINATE_COMMAND

dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        self.TERMINATE_COMMAND = TERMINATE_COMMAND
        self.llm = OpenAI(
            api_key=os.getenv('LLM_API_KEY'),
            base_url=os.getenv('BASE_URL')
        )

        self.messagesHistory = [
            {
                'role': "system",  # user, system and assistent
                'content': SYSTEM_PROMPT_SENTIMENT_BOT,
            }
        ]

    def sentiment_analysis(self, text):
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0.1,
            messages=[
                *self.messagesHistory,
                {'role': 'user', 'content': text}
                ]
        )
        return response.choices[0].message.content

def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('the movie is perfect')
    print(sentiment)


if __name__ == "__main__":
    main()