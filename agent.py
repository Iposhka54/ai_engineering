import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from constants import TERMINATE_COMMAND

dotenv.load_dotenv()

def get_weather(city: str) -> dict:
    """Get the current weather for a city.

    Args:
        city: The name of the city.
    """
    print(f'Getting weather for {city}')
    return {'city': city, 'weather': 'sunny, 22C'}


search_tool = TavilySearch(max_results=1)

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-120b',
            temperature=0.5
        )
        self.messages = [
            SystemMessage('Give short answers, use the provided tools whenever needed')
        ]

        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )

    def chat_loop(self):
        while True:
            user_input = input(f'Ask something: (type "{TERMINATE_COMMAND}" for terminate): ').strip()
            if user_input == TERMINATE_COMMAND:
                break

            self.messages.append(HumanMessage(user_input))

            response = self.agent.invoke({'messages': self.messages})
            self.messages.append(response['messages'][-1])

            print(response['messages'][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()

if __name__ == '__main__':
    main()