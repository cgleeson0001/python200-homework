"""Code the Dream Python 200 — Week 7 warmup: tool-using agents.
Run from inside assignments_07: python warmup_07.py
Review the printed live responses and fill in the labeled observation comments.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Any
from dotenv import load_dotenv
import pandas as pd
from scipy.stats import pearsonr
from openai import OpenAI
from smolagents import tool, ToolCallingAgent, CodeAgent, OpenAIServerModel

load_dotenv(Path(__file__).resolve().parent / '.env')
BASE = Path(__file__).resolve().parent
API_KEY = os.getenv('OPENAI_API_KEY')

# --- Lesson 02: Tool definitions and ReAct loop ---
# Q1

def celsius_to_fahrenheit(celsius: float) -> str:
    """Convert a Celsius temperature to Fahrenheit and return it as a formatted string."""
    fahrenheit = (celsius * 9 / 5) + 32
    return f"{celsius}°C is {fahrenheit}°F"

celsius_schema = {
    'type': 'function',
    'function': {
        'name': 'celsius_to_fahrenheit',
        'description': 'Convert Celsius temperature to Fahrenheit.',
        'parameters': {
            'type': 'object',
            'properties': {'celsius': {'type': 'number', 'description': 'Temperature in degrees Celsius'}},
            'required': ['celsius'],
            'additionalProperties': False,
        },
    },
}

def get_current_time() -> str:
    """Return the current system time."""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

time_schema = {
    'type': 'function', 'function': {
        'name': 'get_current_time', 'description': 'Get the current local system date and time.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []},
    },
}

def run_agent(question: str, include_temperature: bool = False) -> tuple[str, list[str], int]:
    """One tool-calling round followed by a final completion when necessary."""
    client = OpenAI(api_key=API_KEY)
    schemas = [time_schema] + ([celsius_schema] if include_temperature else [])
    messages: list[dict[str, Any]] = [
        {'role': 'system', 'content': 'Answer the question. Use provided tools when useful; otherwise answer normally.'},
        {'role': 'user', 'content': question},
    ]
    calls = 1
    reply = client.chat.completions.create(model='gpt-4o-mini', messages=messages, tools=schemas, tool_choice='auto')
    answer = reply.choices[0].message
    used: list[str] = []
    if answer.tool_calls:
        messages.append(answer.model_dump(exclude_none=True))
        for call in answer.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or '{}')
            if name == 'get_current_time':
                output = get_current_time()
            elif name == 'celsius_to_fahrenheit' and include_temperature:
                output = celsius_to_fahrenheit(float(args['celsius']))
            else:
                output = f'Unknown tool: {name}'
            used.append(name)
            messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': output})
        reply = client.chat.completions.create(model='gpt-4o-mini', messages=messages)
        calls += 1
        answer = reply.choices[0].message
    return answer.content or '', used, calls

# Q2 prediction: A time-only agent cannot call a conversion tool because that
# tool isn't in its schema. It may calculate directly without a tool (1 API
# call); if it chooses the time tool, it takes 2. Check actual counts below.

# Q3: Temperature queries may call the conversion tool; the boiling-point
# question may be answered from general knowledge. Inspect real tool logs.

# --- Lesson 03: CSV agent ---
class CsvManager:
    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.filename: str | None = None

    def load_csv(self, filename: str) -> dict:
        """Load a CSV in assignments_07/resources, not arbitrary filesystem paths."""
        path = (BASE / 'resources' / Path(filename).name).resolve()
        if not path.is_relative_to((BASE / 'resources').resolve()) or not path.is_file():
            return {'error': f'CSV not found: {filename} in resources/'}
        self.df = pd.read_csv(path)
        self.filename = path.name
        return {'filename': self.filename, 'shape': list(self.df.shape), 'columns': list(self.df.columns)}

    def summarize_column(self, column: str) -> dict:
        if self.df is None: return {'error': 'No CSV loaded'}
        if column not in self.df.columns: return {'error': f'Unknown column: {column}'}
        return {str(k): (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in self.df[column].describe().to_dict().items()}

    def compute_correlation(self, col1: str, col2: str) -> dict:
        """Compute Pearson correlation and a two-sided p-value."""
        if self.df is None: return {'error': 'No CSV loaded'}
        if col1 not in self.df.columns or col2 not in self.df.columns:
            return {'error': f'Missing column: {[c for c in (col1, col2) if c not in self.df.columns]}'}
        pair = self.df[[col1, col2]].apply(pd.to_numeric, errors='coerce').dropna()
        if len(pair) < 3 or pair[col1].nunique() < 2 or pair[col2].nunique() < 2:
            return {'error': 'Need at least 3 valid varying pairs'}
        r, p = pearsonr(pair[col1], pair[col2])
        return {'col1': col1, 'col2': col2, 'pearson_r': round(float(r), 4), 'p_value': round(float(p), 4)}

    def plot_scatter(self, x: str, y: str, color: str = 'blue') -> dict:
        """Plot two CSV columns. Dot color can be changed through color argument."""
        if self.df is None: return {'error': 'No CSV loaded'}
        if x not in self.df or y not in self.df: return {'error': 'Column not found'}
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        (BASE / 'outputs').mkdir(exist_ok=True)
        fig, ax = plt.subplots()
        ax.scatter(self.df[x], self.df[y], c=color)
        ax.set(xlabel=x, ylabel=y, title=f'{y} vs {x}')
        target = BASE / 'outputs' / 'bike_scatter.png'
        fig.savefig(target, bbox_inches='tight')
        plt.close(fig)
        return {'saved_to': str(target), 'color': color}

csv_manager = CsvManager()

tools_schema = [
    {'type': 'function', 'function': {'name': 'load_csv', 'description': 'Load the bike_commute.csv dataset',
      'parameters': {'type': 'object', 'properties': {'filename': {'type': 'string'}}, 'required': ['filename']}}},
    {'type': 'function', 'function': {'name': 'summarize_column', 'description': 'Summarize a column of the loaded data',
      'parameters': {'type': 'object', 'properties': {'column': {'type': 'string'}}, 'required': ['column']}}},
    {'type': 'function', 'function': {'name': 'compute_correlation', 'description': 'Calculate Pearson correlation and p-value for two columns',
      'parameters': {'type': 'object', 'properties': {'col1': {'type': 'string'}, 'col2': {'type': 'string'}}, 'required': ['col1', 'col2']}}},
    {'type': 'function', 'function': {'name': 'plot_scatter', 'description': 'Create a scatter plot and save it',
      'parameters': {'type': 'object', 'properties': {'x': {'type': 'string'}, 'y': {'type': 'string'}, 'color': {'type': 'string'}}, 'required': ['x','y']}}},
]
node_tools = {'load_csv': csv_manager.load_csv, 'summarize_column': csv_manager.summarize_column,
              'compute_correlation': csv_manager.compute_correlation, 'plot_scatter': csv_manager.plot_scatter}
SYSTEM_PROMPT = ('You are a CSV analysis assistant. Always load the CSV before analysis. '
                 'Call available tools to answer questions, do not invent results. '
                 'If a tool is missing, explain the limitation.')

def run_agent_cycle(messages: list[dict], user_request: str, max_rounds: int = 8) -> str:
    client = OpenAI(api_key=API_KEY)
    messages.append({'role': 'user', 'content': user_request})
    for _ in range(max_rounds):
        response = client.chat.completions.create(model='gpt-4o-mini', messages=messages,
                                                   tools=tools_schema, tool_choice='auto')
        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content or '(empty response)'
        for call in msg.tool_calls:
            try:
                params = json.loads(call.function.arguments or '{}')
                output = node_tools[call.function.name](**params)
            except Exception as exc:
                output = {'error': str(exc)}
            messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': json.dumps(output, default=str)})
    return 'Tool-round limit reached.'

# --- Lesson 04: smolagents ---
@tool
def load_bike_csv(filename: str) -> dict:
    """Load a bike CSV into the shared CSV manager.

    Args:
        filename: Name of the CSV file under the resources folder.
    """
    return csv_manager.load_csv(filename)

@tool
def summarize_bike_column(column: str) -> dict:
    """Summarize a column in the loaded bike CSV.

    Args:
        column: Exact column name to summarize.
    """
    return csv_manager.summarize_column(column)

@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson r correlation and p-value for two numeric CSV columns.

    Args:
        col1: First numeric column name.
        col2: Second numeric column name.
    """
    return csv_manager.compute_correlation(col1, col2)

@tool
def plot_bike_scatter(x: str, y: str, color: str = 'blue') -> dict:
    """Save a scatter plot for two bike commute columns.

    Args:
        x: Column name on the horizontal axis.
        y: Column name on the vertical axis.
        color: Matplotlib dot color such as blue or green.
    """
    return csv_manager.plot_scatter(x, y, color)

TOOLS = [load_bike_csv, summarize_bike_column, compute_correlation, plot_bike_scatter]

# Q9 Reflection:
# ToolCallingAgent suits business workflows with restricted, well-tested actions
# (e.g. look up an order status) because the interface is bounded by tool schemas.
# CodeAgent is flexible for exploratory analysis but generated Python may execute
# unexpected operations or access resources; permissions and sandboxing matter.

def main():
    if not API_KEY: raise RuntimeError('Add OPENAI_API_KEY to assignments_07/.env')
    # Q1
    for temp in (0, 100, -40): print('Q1:', celsius_to_fahrenheit(temp))
    # Q2
    answer, used, count = run_agent('Convert 100 degrees Celsius to Fahrenheit')
    print('Q2 result:', answer, 'tools:', used, 'API calls:', count)
    # Q2 Reflection:
    # I predicted that the agent would not call a tool because
    # its only available tool was get_current_time.
    # The agent answered the Celsius question using its own knowledge.
    # It made 1 API call and did not use any tools.
    # This matched my prediction.
    # Q3
    for label, question in [('A','What is 37 degrees Celsius in Fahrenheit?'),
                             ('B','What is the boiling point of water in plain English?')]:
        answer, used, count = run_agent(question, include_temperature=True)
        print(f'Q3 Response {label}:', answer, 'tools:', used, 'API calls:', count)
    # Q3 Reflection:
    # Response A called celsius_to_fahrenheit because the question
    # requested a temperature conversion. It made 2 API calls.
    #
    # Response B did not call a tool because the agent could explain
    # the boiling point of water using its general knowledge.
    # It made only 1 API call.
    # Q4–Q6
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    result = run_agent_cycle(messages, 'Load bike_commute.csv and compute the correlation between avg_traffic_density and avg_speed_kmh.')
    print('Q5 result:', result)
    # Q6 roles: system=instructions; user=request; assistant=reasoning/tool request;
    # tool=actual observed output. The sequence shows Reason → Act → Observe.
    print('Q6 conversation:', json.dumps(messages, indent=2, default=str))
    # Q7 Reflection:
    # Smolagents automatically generated the tool description
    # using the function name, docstring, parameter names, and types.
    # In Q4, I had to write the JSON schema manually.
    # With smolagents, I still need to provide clear descriptions
    # and type hints so the agent knows when and how to use the tool.
    print('Q7 description:', compute_correlation.description)
    # Q8: use one model and same available tools for each agent
    model = OpenAIServerModel(model_id='gpt-4o-mini', api_key=API_KEY)
    tool_agent = ToolCallingAgent(tools=TOOLS, model=model, max_steps=8)
    code_agent = CodeAgent(tools=TOOLS, model=model, max_steps=8,
                           additional_authorized_imports=['pandas', 'matplotlib', 'matplotlib.pyplot'])
    prompt = 'Load bike_commute.csv. Plot avg_heart_rate vs duration_min as a scatter plot with green dots.'
    response_tool = tool_agent.run(prompt)
    print('Q8 ToolCallingAgent:', response_tool)
    response_code = code_agent.run(prompt, additional_args={'csv_manager': csv_manager})
    print('Q8 CodeAgent:', response_code)
    # Q8 Reflection:
    # Both agents successfully created a scatter plot with green dots.
    # The ToolCallingAgent used the predefined load and plotting tools.
    # The CodeAgent generated Python code to call those tools.
    #
    # Both agents followed the color instruction.
    # The ToolCallingAgent is useful for structured, predictable tasks,
    # while the CodeAgent is more flexible for custom analysis.
    #
    # I also encountered a Matplotlib threading warning, which showed
    # why a non-interactive plotting backend is useful.

    # Q9 Reflection:
    #
    # 1. A ToolCallingAgent would be better for a customer service
    # assistant that looks up orders, checks shipping status, and
    # processes approved requests using predefined tools.
    # These tasks have clear boundaries and specific operations.
    #
    # 2. A CodeAgent can generate and execute Python code, which
    # introduces risks such as unintended file changes, unsafe
    # operations, or resource-intensive computations.
    # A ToolCallingAgent is more restricted because it can only
    # call tools that the developer explicitly provides.
if __name__ == '__main__':
    main()
