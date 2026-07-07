from typing import TypedDict , Annotated
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph , START , END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
load_dotenv()
# Tool Create.
search_tool = TavilySearch(max_result=4)
tool = [search_tool]
tool_node = ToolNode(tool)

# Create LLM.
writer_llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0.5)
writer_llm = writer_llm.bind_tools(tool)
reviear_llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0.1)

# Create State.
class State(TypedDict):
    user_input : str
    messages : Annotated[list,add_messages]
    draft : str
    isapproved : bool
    feedback : str
    attempt : int
    
# Create Node.
def writer(state:State)->dict:
    """Writes (or rewrites) the LinkedIn post. Can call Tavily to search first."""
    writer_prompt = (
        "You are an expert LinkedIn content writer. Your job is to write "
        "engaging, professional LinkedIn posts about the given topic. "
        "If the topic requires up-to-date information, statistics, or "
        "current trends, use the web search tool to gather fresh context "
        "before writing. If you have already received feedback on a "
        "previous draft, carefully address every point in the new draft. "
        "Rules for good LinkedIn posts: strong hook in the first line, "
        "1 clear takeaway, easy to skim (short paragraphs), around "
        "150-200 words, ends with a question or call-to-action to invite "
        "engagement. Do not use hashtags."
    )
    attempt = state.get('attempt',0) + 1
    topic = state["user_input"]
    if attempt == 1:
        user_message = (
            f"Write a LinkedIn post on this topic {topic}"
            f"if you need current info search the web first "
        )
    else:
        feddback = state["feedback"]
        user_message = (
            f"your previous draft on '{topic}' was rejected"
            f"Here is the reviewer's feedback \n\n {feddback}\n\n"
            f"Write a new, improved draft that fixes every issue mentiond"
            f"do not repeat the same mistake"
        )
    message = [('system',writer_prompt),('human',user_message)]
    response = writer_llm.invoke(message)
    return {
        'attempt':attempt,
        'messages':[('human',user_message),response]
    }
    

def extract_draft(state:State)->dict:
    """After the writer finishes tool calls, pulls the final text out as the draft."""
    message = state["messages"][-1]
    draft = message.content
    print(f"\n\n generated post \n {draft} \n ")
    return {
        'draft':message
    }
    
def reviwer(state:State)->dict:
    """Reviews the draft and decides: approve or reject with feedback."""
    reviwer_prompt = (
        "You are a strict LinkedIn content reviewer. You judge whether a "
        "post is publish-ready. Evaluate against these criteria:\n"
        "1. Strong hook in the first line\n"
        "2. One clear, valuable takeaway\n"
        "3. Easy to skim — uses short paragraphs\n"
        "4. Roughly 150-200 words\n"
        "5. Ends with an engaging question or CTA\n"
        "6. Professional but human tone (not corporate-robotic)\n"
        "7. No hashtags\n\n"
        "Respond in exactly this format:\n"
        "VERDICT: APPROVED or REJECTED\n"
        "FEEDBACK: <one short paragraph explaining why>\n\n"
        "Be strict but fair. Approve only if the post genuinely meets all "
        "criteria. Reject if even one criterion is clearly missing."
    )
    draft = state["draft"]
    user_message = (
        f"review this LinkedIn post draft : \n"
        f"{draft}\n"
        f"give your reviews"
    )
    response = reviear_llm.invoke(
        [('system',reviwer_prompt),('human',user_message)]
    )
    plain_text = response.content.strip()
    isapproved = "APPROVED" in plain_text.upper().split('FEEDBACK')[0]
    if 'FEEDBACK:' in plain_text:
        feedback = plain_text.split('FEEDBACK:',1)[1].strip()
    else:
        feedback = plain_text
    verdict = "APPROVED" if isapproved else "REJECTED"
    print(f"[Verdict: {verdict}]")
    print(f"[Feedback: {feedback}]")
    return {
        'feedback':feedback,
        'isapproved':isapproved
    }
    
def stop_loop(state:State)->dict:
    if state["attempt"]>=4:
        print("reached max attempts")
        return END
    if state["isapproved"]:
        print("post haas been approved \n")
        return END
    return 'writer'

def stop_tool(state:State)->dict:
    message = state["messages"][-1]
    if getattr(message,'tool_calls',None):
        return 'tool'
    return 'extract_draft'

# Create Graph
graph = StateGraph(State)
# Add Node.
graph.add_node('writer',writer)
graph.add_node('reviwer',reviwer)
graph.add_node('extract_draft',extract_draft)
graph.add_node('tool',tool_node)
# Add Edge and Conditional Edge.
graph.add_edge(START,'writer')
graph.add_conditional_edges('writer',stop_tool)
graph.add_edge('tool', 'writer')
graph.add_edge('extract_draft','reviwer')
graph.add_conditional_edges('reviwer',stop_loop)
# Compile
app = graph.compile()
print("=" * 55)
print("Welcome to the LinkedIn Post Generator")
print("=" * 55)
print("\nThis tool will draft a LinkedIn post for you, review it")
print("itself, and iterate until it's publish-ready.")

print("=" * 55)

topic = input("\nWhat topic do you want a LinkedIn post about?\n> ").strip()
if not topic:
    print("\nNo topic given. Exiting.")
else:
    print("\nStarting generation...\n")

    initial_state = {
        'user_input':topic, 
        'messages' :[],
        'draft' : "",
        'isapproved' : False,
        'feedback' : "",
        'attempt' : 0
    }

    final_state = app.invoke(initial_state)

    print("\n" + "=" * 55)
    print("FINAL LINKEDIN POST")
    print("=" * 55)
    print(final_state["draft"])
    print("=" * 55)
    print(f"Total attempts: {final_state['attempt']}")
    print(f"Approved: {final_state['isapproved']}")