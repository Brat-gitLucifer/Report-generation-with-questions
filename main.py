from langchain_core.messages import HumanMessage, SystemMessage
from uipath_langchain.chat.models import UiPathChat
from langgraph.graph import START, StateGraph, END
from pydantic import BaseModel
from uipath import UiPath
import os

sdk = UiPath()

class GraphState(BaseModel):
    topic: str
    type_of_qustion: str
    number_of_questions: int

class GraphOutput(BaseModel):
    report: str

def Upload_to_bucket(content: str):
    with open("report-generation.txt","w") as f:
        f.write(content)
        f.close()
    
    sdk.buckets.upload(
        name = "Content_Storage",
        blob_file_path = "report-generation.txt",
        source_path = "report-generation.txt",
        folder_path = "Shared"
    )

async def generate_report(state: GraphState) -> GraphOutput:
    llm_model = UiPathChat(
        model = "anthropic.claude-3-5-sonnet-20240620-v1:0",
        temperature = 0,
        max_token = 1024,
        timeout = None,
        max_retries = 2,
    )

    system_prompt = """
    You are report and qna generator. You role is to generate a report on the topic {user_topic} in about 200-300 words and also generate {num_questions} questions of type {question_type}.
    You report should be precise and relevant for the topic requested and make sure to add as many as latest information possible.
    The questions that you will generate based on the type of question user has specified, the answers should most likely be available in the report you geneerated.
    All your generated data has to be profession and true to the topic being requested.
    """
    message = system_prompt.format(user_topic=state.topic, num_questions=state.number_of_questions, question_type=state.type_of_qustion)
    output = await llm_model.ainvoke(message)
    Upload_to_bucket(output.content)
    return GraphOutput(report=output.content)

builder = StateGraph(GraphState, output=GraphOutput)

builder.add_node("generate_report", generate_report)

builder.add_edge(START, "generate_report")
builder.add_edge("generate_report", END)

graph = builder.compile()