"""

Routing Example - Multi-Strategy Query Routing with LangGraph

Specialized Agents:
    - **Billing Agent**: Handles billing, payment, and order-related queries.
    - **Technical Agent**: Handles bugs, errors, and technical support queries.
    - **FAQ/General Agent**: Handles general information and help queries.


Routing Strategies :
    1. **ML-Based Routing** (ml_router): Uses TF-IDF vectorization + Logistic Regression
       trained on sample data to classify queries.
    2. **LLM-Based Routing** (ll_router_node): Uses an LLM with a prompt to classify
       the query into a category.
    3. **Embedding-Based Routing** (embedding_router_node): Computes cosine similarity
       between the query embedding and precomputed route embeddings to find the best match.
    4. **Rule-Based Routing** (rule_router_node): Uses keyword matching to classify
       queries into categories. 

Dependencies can be:
llm_api: for llm based routing.
scikit-learn: For TF-IDF vectorization and Logistic Regression (ML-based routing).
langchain_core: For prompt templates and output parsers.
langgraph: For building the stateful agent graph with conditional routing.
numpy: For cosine similarity computation in embedding-based routing.

"""


# llm_utils
from langchain_groq import ChatGroq

from langchain_huggingface import HuggingFaceEmbeddings

def intialize_groq_llm() -> ChatGroq:
    """Intialize the Groq llm"""
    return ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key="<add you llm key>",
    temperature=0.0
)

def intialize_embedding_model() -> HuggingFaceEmbeddings:
    model_name = "sentence-transformers/all-mpnet-base-v2"
    model_kwargs = {"device": "cpu"}
    encode_kwargs = {"normalize_embeddings": False}

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )


# Code Implementation

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END

import numpy as np
from pprint import pprint

# Ml Based Router

# Sample Data

texts = [
    "refund and not received",
    "payemet failed",
    "app is crashing",
    "bug in the system",
    "whats is your service request",
    "how deoes it work"
]

labels = [
    "billing",
    "billing",
    "technical",
    "technical",
    "geenral",
    "general"
]

vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(x, labels)

def ml_router(state):
    """ML based router to classify the user query using Logistic regression"""

    query = state["query"]
    x = vectorizer.transform([query])

    response = model.predict(x)[0]
    
    return {"route": response}


# LLM based Router


router_prompt = ChatPromptTemplate.from_template(
    """
Analyze the user query and output ONLY one category:
- billing
- technical
- general

Query : {query}
"""
)

llm = intialize_groq_llm()

llm_router_chain = router_prompt | llm | StrOutputParser()

def llm_router(state):
    """LLM based classifer for user query"""
    response = llm_router_chain.invoke(state["query"])
    category = lambda t: 'technical' if 'technical' in t.lower() else 'billing' if 'billing' in t.lower() else 'general'
    return {"route": category(response)}




# Embedding Based Router
routes = {
    "billing" : "track order, delivery, payment",
    "technical": "bug crash, product featues, framework",
    "general": "general query, FAQ, help information"
}

embeddings = intialize_embedding_model()

route_vectors = {
    key: embeddings.embed_query(value)
    for key ,value in routes.items()
}

def consine_similarity(a,b):
    return np.dot(a,b)/np.linalg.norm(a) * np.linalg.norm(b)

def embedding_router(state):
    """Embedding based router to classify user query"""

    query = state["query"]
    query_vec = embeddings.embed_query(query)

    best_route = 'general'
    best_score = -1

    for route, vec in route_vectors.items():
        score = consine_similarity(query_vec, vec)
        if score > best_score:
            best_score = score
            best_route = route

    return {"route": best_route}


# Rule based Router
def rulebase_router(state):
    """Rule based classifier to classiy the user query"""
    query = state["query"]
    if any(word in query for word in ["order", "delivery", "shipment", "price"]):
        return {"route": "billing"}
    elif any(word in query for word in ["error", "bug", "crash", "notworking"]):
        return {"route": "technical"}
    else :
        return {"route": "general"}
    
def create_agent_chain(prompt_message: str):
    return ChatPromptTemplate.from_template(prompt_message) | llm | StrOutputParser()

billing_chain = create_agent_chain("You are a billing support agent. Answer in one line max 10 words: {query}")
tech_chain = create_agent_chain("You are technical support agent. Answer in one line max 10 words: {query}")
faq_chain = create_agent_chain("You are general FAQ support agent. Answer in one line max 10 words: {query}")


class AgentState(TypedDict):
    query: str
    route: str
    response: str


# intialize the graph
graph = StateGraph(AgentState)

def billing_node(state: AgentState):
    """Invokes the billing chain and returns the reponse"""
    return {"response": billing_chain.invoke({"query": state["query"]})}

def tech_node(state: AgentState):
    """Invokes the billing chain and returns the reponse"""
    return {"response": tech_chain.invoke({"query": state["query"]})}

def faq_node(state: AgentState):
    """Invokes the billing chain and returns the reponse"""
    return {"response": faq_chain.invoke({"query": state["query"]})}

graph.add_node("router", ml_router)
graph.add_node("billing", billing_node)
graph.add_node("technical", tech_node)
graph.add_node("general", faq_node)

graph.add_conditional_edges(
    "router",
    lambda state: "done" if state.get("response") else state["route"],
    {
        "billing": "billing",
        "technical": "technical",
        "general": "general",
        "done": END
    }
)

graph.set_entry_point("router")

app = graph.compile()

if __name__ == "__main__":
    try:
        while True:
            user_input = input(f"User:- ").strip()
            if not user_input:
                continue
            response = app.invoke({"query": user_input})
            pprint(response)
    except KeyboardInterrupt:
        print("Goodbye for now!!")

