import dotenv
from transformers import pipeline
from constants import SYSTEM_PROMPT_SENTIMENT_BOT, TERMINATE_COMMAND

dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        self.TERMINATE_COMMAND = TERMINATE_COMMAND
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')
        self.labels = ['positive', 'negative', 'neutral']
        self.messagesHistory = [
            {
                'role': "system",  # user, system and assistent
                'content': SYSTEM_PROMPT_SENTIMENT_BOT,
            }
        ]

    def sentiment_analysis(self, text):
        result = self.classifier(text, candidate_labels=self.labels)
        return result

def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('the movie is perfect')
    print(sentiment)


if __name__ == "__main__":
    main()