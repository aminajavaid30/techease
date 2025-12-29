from app.llm import get_llm
from app.memory import get_memory
from app.conversation_retrieval_chain import create_chain

class TechEaseAssistant:
    def __init__(self):
        self.llm = get_llm()
        self.memory = get_memory()
        self.chain = create_chain(self.llm, self.memory)

    def chat(self, user_input: str):
        response = self.chain.invoke({"question": user_input})
        return response["answer"]
