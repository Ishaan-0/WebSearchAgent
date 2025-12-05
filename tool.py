from langchain.tools import tool
from langchain_ollama import ChatOllama
import requests
from dotenv import load_dotenv, find_dotenv
import os


if find_dotenv():
    load_dotenv(find_dotenv())
else:
    print("No .env file found")
    exit()
    
serpapi_api_key = os.getenv("SERP_API_KEY")

llm = ChatOllama(model="llama3.1:8b-instruct-q4_0", temperature=0.0)
 
def serp_search(query: str, num: int = 3) -> str:    
    search_url = "https://serpapi.com/search"
    params = {
        "api_key": serpapi_api_key,
        "engine": "google",
        "q": query,
        "num": num+1
    }
    
    search_result = requests.get(search_url, params=params)
    data = search_result.json()
    results = data.get("organic_results", [])[:num]
    if not results:
        return "No results found."
    lines = []
    for result in results:
        title = result.get("title", "No title")
        snippet = result.get("snippet", "No snippet")
        link = result.get("link", "No link")
        lines.append(f"Title: {title}\nSnippet: {snippet}\nLink: {link}\n")
    
    return f"\n------\n".join(lines)

@tool 
def search_tool(topic: str) -> str:
    """
    Search the web for information on a specific topic. 
    Use this when user asks for current facts, data, or external resources.
    
    Args:
        topic (str): The search query string.
        num (int): The number of results to return. Defaults to 5.
    """
    return serp_search(query=topic, num=5)

def ollama_outline(topic: str) -> str:
    prompt = (
        f"Create a detailed learning outline on the topic: {topic}.\n"
        "Use 4-6 bullet points, focused on practice and real-world applications."
    )
    response = llm.invoke([{"role": "user", "content": prompt}])
    return response.content

@tool 
def outline_tool(topic: str) -> str:
    """
    Generates a structured learning outline for a given topic.
    Useful for breaking down a broad subject into studyable chunks.
    
    Args:
        topic (str): The subject to outline (e.g., 'Linear Algebra').
    """
    return ollama_outline(topic=topic)

if __name__ == "__main__":
    print(serp_search("What is the capital of Texas?", 5))
    print("--"*10)
    print(ollama_outline("Machine Learning"))
    

