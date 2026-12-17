from agentrely import AgentEvaluator
from dotenv import load_dotenv
load_dotenv()

evaluator = AgentEvaluator(model="gpt-4.1-mini")
agent_response = "<html><body><input type=\"text\" name=\"username\" >"
result = evaluator.evaluate(
    query="Generate an input text",
    output=agent_response,
)

print(result.to_markdown_table())
