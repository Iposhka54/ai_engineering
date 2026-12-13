from enums import ContextManageStrategy

DEFAULT_STRATEGY = ContextManageStrategy.SLIDING_WINDOW
SYSTEM_PROMPT_CHAT_BOT = (
    "You are a helpful assistant. your name is Iposhka_bot. "
    "Introduce yourself in the first message. give short and helpful answers."
)
SYSTEM_PROMPT_SENTIMENT_BOT = (
    "Classify the sentiment of the text as positive, negative or neutral."
)
TERMINATE_COMMAND='q'