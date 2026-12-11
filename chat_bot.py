from time import sleep

import dotenv
import os
from openai import OpenAI
from enums import ContextManageStrategy

dotenv.load_dotenv()

DEFAULT_STRATEGY = ContextManageStrategy.SLIDING_WINDOW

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
        raw_iter = os.getenv("ITERATION_TO_MANAGE_CONTEXT")
        if raw_iter is None:
            raise RuntimeError("ITERATION_TO_MANAGE_CONTEXT is required")
        self.iteration_to_manage_context = int(raw_iter)
        if self.iteration_to_manage_context < 2:
            raise ValueError(
                f"ITERATION_TO_MANAGE_CONTEXT must be >= 2, got {self.iteration_to_manage_context}"
            )
        raw_strategy = os.getenv("CONTEXT_MANAGE_STRATEGY")
        if raw_strategy is None:
            print(f'CONTEXT_MANAGE_STRATEGY not provided, use default strategy: {DEFAULT_STRATEGY.value}')
            self.strategy = DEFAULT_STRATEGY
        else:
            self.manage_context_strategy = ContextManageStrategy(raw_strategy.strip().upper())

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
        iteration = 0
        while True:
            user_input = input(f'Ask something: (type "{self.TERMINATE_COMMAND}" for terminate): ').strip()
            if user_input == self.TERMINATE_COMMAND:
                break
            bot_answer = self.bot(user_input)
            print(bot_answer)
            iteration += 1

            if iteration == self.iteration_to_manage_context:
                iteration = 0
                print(
                    f"\nPROGRAM: managing context after "
                    f"{self.iteration_to_manage_context} iterations "
                    f"(strategy: {self.manage_context_strategy.value})\n"
                )
                self.manage_context()

    def report(self):
        for message in self.messagesHistory:
            print(message)
        print(f'Consumed tokens: {self.total_tokens}')

    def manage_context(self):
        if self.manage_context_strategy is ContextManageStrategy.SLIDING_WINDOW:
            self._sliding_window()
        elif self.manage_context_strategy is ContextManageStrategy.SUMMARIZING:
            self._summarize()
        else:
            raise NotImplementedError(self.manage_context_strategy)

    def _sliding_window(self):
        keep_pairs = 5  # сколько последних пар диалога оставить todo:вынести в env
        system = [m for m in self.messagesHistory if m["role"] == "system"]
        dialog = [m for m in self.messagesHistory if m["role"] != "system"]

        dialog = dialog[-(keep_pairs * 2):]
        self.messagesHistory = system + dialog

        print(f"[sliding_window] kept system + last {len(dialog)} dialog messages")

    def _summarize(self):
        keep_pairs = 2
        system = [m for m in self.messagesHistory if m["role"] == "system"]
        dialog = [m for m in self.messagesHistory if m["role"] != "system"]

        if len(dialog) <= keep_pairs * 2:
            print("[summarize] too short, nothing to summarize")
            return

        to_summarize = dialog[: -keep_pairs * 2]
        recent = dialog[-keep_pairs * 2:]

        summary_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in to_summarize
        )

        summary_response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize the following dialogue briefly, "
                        "keeping key facts, decisions and user preferences."
                    ),
                },
                {"role": "user", "content": summary_text},
            ],
        )
        summary = summary_response.choices[0].message.content

        if summary_response.usage:
            self.total_tokens += summary_response.usage.total_tokens

        new_system = system + [{
            "role": "system",
            "content": f"Summary of earlier conversation:\n{summary}",
        }]
        self.messagesHistory = new_system + recent

        print(f"[summarize] compressed {len(to_summarize)} messages into a summary")

def main():
    bot = ChatBot()
    bot.chat()
    bot.report()

if __name__ == '__main__':
    main()