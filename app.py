from flask import Flask, render_template, request
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import markdown  # Add this import at the top

# Load environment variables
load_dotenv()

# Set Gemini API Key
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Initialize Flask app
app = Flask(__name__)

# Initialize Gemini model (via LangChain)
llm = ChatGoogleGenerativeAI(model="models/gemini-1.5-flash-latest", temperature=0.2)

# 🔍 Step 1: Classify user's query into energy-specific category
def classify_problem(state: dict) -> dict:
    prompt = (
        "You are a smart energy assistant. Classify the user's concern below into one of the categories:\n"
        "- Optimization (ways to reduce energy usage)\n"
        "- Appliances (recommend energy-efficient appliances)\n"
        "- Renewables (options like solar, wind, etc.)\n\n"
        f"Problem: {state['problem']}\n"
        "Respond with only one word: Optimization, Appliances, or Renewables."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    state["category"] = response.content.strip()
    return state

# 🔀 Step 2: Route to the right handler
def problem_router(state: dict) -> str:
    cat = state["category"].lower()
    if "optimization" in cat:
        return "optimization"
    elif "appliances" in cat:
        return "appliances"
    elif "renewables" in cat:
        return "renewables"
    return "optimization"

# 💡 Step 3: Optimization response (reduce energy use)
def optimization_node(state: dict) -> dict:
    prompt = (
        f"You are an energy advisor. The user says: '{state['problem']}'. "
        "Give personalized, specific recommendations to reduce energy consumption in homes or businesses."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    state["answer"] = response.content.strip()
    return state

# ⚙️ Step 4: Recommend energy-efficient appliances
def appliances_node(state: dict) -> dict:
    prompt = (
        f"You are an expert on energy-efficient appliances. The user says: '{state['problem']}'. "
        "Suggest energy-saving appliances with reasons. Mention brands or models if relevant."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    state["answer"] = response.content.strip()
    return state

# ☀️ Step 5: Suggest renewable energy options
def renewables_node(state: dict) -> dict:
    prompt = (
        f"You are a renewable energy consultant. The user says: '{state['problem']}'. "
        "Explain suitable options like solar/wind, cost estimates, benefits, and any available subsidies."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    state["answer"] = response.content.strip()
    return state

# 🌐 Main Route
@app.route("/", methods=["GET", "POST"])
def index():
    response = None
    category = None

    if request.method == "POST":
        problem = request.form["problem"]
        state = {"problem": problem}

        # Step-by-step processing
        state = classify_problem(state)
        category = problem_router(state)

        if category == "optimization":
            state = optimization_node(state)
        elif category == "appliances":
            state = appliances_node(state)
        elif category == "renewables":
            state = renewables_node(state)

        # Convert response to HTML using markdown
        if "answer" in state:
            response = markdown.markdown(state["answer"])

    return render_template("index.html", response=response, category=category)

# 🚀 Run the app
if __name__ == "__main__":
    app.run(debug=True)
