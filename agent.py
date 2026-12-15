import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from constants import TERMINATE_COMMAND

dotenv.load_dotenv()

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-120b',
            temperature=0.5
        )
        self.messages = [
            SystemMessage('Give short answers')
        ]

    def chat_loop(self):
        while True:
            user_input = input(f'Ask something: (type "{TERMINATE_COMMAND}" for terminate): ').strip()
            if user_input == TERMINATE_COMMAND:
                break

            self.messages.append(HumanMessage(user_input))

            response = self.llm.invoke(self.messages)
            self.messages.append(response)
            print(response.content)


def main():
    agent = Agent()
    agent.chat_loop()

if __name__ == '__main__':
    main()