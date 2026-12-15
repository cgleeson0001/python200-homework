"""Week 7: World Happiness CodeAgent project.
Run inside assignments_07 with a populated happiness_project/ folder.
IMPORTANT: Replace the observation notes at bottom with actual outputs after running.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import pandas as pd
from scipy.stats import pearsonr
from dotenv import load_dotenv
from smolagents import tool, CodeAgent, OpenAIServerModel

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / '.env')
api_key = os.getenv('OPENAI_API_KEY')
DATA_DIR = BASE / 'happiness_project'
OUTPUT_DIR = BASE / 'outputs'
df: pd.DataFrame | None = None
COLUMN_NAMES = {
    'Country': 'country', 'Regional indicator': 'region',
    'Happiness score': 'happiness_score', 'Ladder score': 'happiness_score',
    'GDP per capita': 'gdp_per_capita',
}

@tool
def load_happiness_data() -> dict:
    """Load and merge the 2015–2024 World Happiness CSVs into shared memory.

    Returns:
        Dictionary with shape and column names for the merged dataset.
    """
    global df
    paths = sorted(DATA_DIR.glob('world_happiness_*.csv'))
    if not paths:
        return {'error': f'No world_happiness_*.csv files found in {DATA_DIR}'}
    frames = []
    for path in paths:
        year_df = pd.read_csv(path, sep=';', decimal=',')
        year_df = year_df.rename(columns=COLUMN_NAMES)
        year_df['year'] = int(path.stem.split('_')[-1])
        frames.append(year_df)
    df = pd.concat(frames, ignore_index=True)
    return {'shape': list(df.shape), 'columns': list(df.columns)}

@tool
def summarize_column(column: str) -> dict:
    """Get descriptive statistics for one column of World Happiness data.

    Args:
        column: Exact column name, such as happiness_score.
    """
    if df is None: return {'error': 'No data loaded; call load_happiness_data first'}
    if column not in df: return {'error': f'Unknown column: {column}'}
    return {str(k): (float(v) if isinstance(v, (float, int)) else str(v))
            for k, v in df[column].describe().to_dict().items()}

@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson r and p-value between numeric happiness columns.

    Args:
        col1: Name of the first numeric column.
        col2: Name of the second numeric column.
    """
    if df is None: return {'error': 'No data loaded; call load_happiness_data first'}
    if col1 not in df or col2 not in df: return {'error': 'Column not found'}
    pairs = df[[col1,col2]].apply(pd.to_numeric, errors='coerce').dropna()
    if len(pairs) < 3: return {'error': 'Not enough numeric pairs'}
    r, p = pearsonr(pairs[col1], pairs[col2])
    return {'col1': col1, 'col2': col2, 'pearson_r': round(float(r), 4),
            'p_value': round(float(p), 4)}

@tool
def get_top_n_countries(column: str, year: int, n: int = 5) -> dict:
    """Rank the top N countries in a given year by a numeric column.

    Args:
        column: Exact column to sort on, such as happiness_score.
        year: Year to filter to, from 2015 through 2024.
        n: Number of countries to return, default five.
    """
    if df is None: return {'error': 'No data loaded; call load_happiness_data first'}
    if column not in df or 'country' not in df: return {'error': 'Required column missing'}
    if n < 1: return {'error': 'n must be positive'}
    year_data = df[df['year'] == year]
    if year_data.empty: return {'error': f'No records for year {year}'}
    result = year_data.sort_values(column, ascending=False).head(n)[['country', column]]
    return {'year': year, 'ranked': result.to_dict(orient='records')}

SYSTEM_PROMPT = """You are a data analyst assistant for the World Happiness dataset.
Use the four tools for loading, summarizing, correlating, and ranking data.
Write Python code directly when a task needs custom analysis or charts.
IMPORTANT: load_happiness_data() RETURNS ONLY A METADATA DICTIONARY, never
the data rows. A full pandas DataFrame called happiness_df is PROVIDED to
you as a Python variable via additional_args in EVERY RUN. For analysis
or plotting use happiness_df directly. Never construct a DataFrame from
load_happiness_data() results, and never loop over its result as rows.
For the region plot: happiness_df.groupby(['year', 'region'],
observed=True)['happiness_score'].mean().unstack('region').plot()
with year on the x-axis; save to outputs/happiness_by_region.png.
For yearly averages, group ALL rows by year, not only top countries.
Do not import os in generated code. Be concise and don't invent results."""

QUERIES = [
    'Load the happiness data and tell me its shape and column names.',
    'Summarize the happiness_score column.',
    'What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?',
    'Show me the top 5 happiest countries in 2020.',
    'Plot happiness_score over the years as a line chart, with one line per region. Save the plot to outputs/happiness_by_region.png.',
]

def main():
    if not api_key: raise RuntimeError('Missing OPENAI_API_KEY in assignments_07/.env')
    if not list(DATA_DIR.glob('world_happiness_*.csv')):
        raise FileNotFoundError(f'Copy the happiness_project CSVs to {DATA_DIR}')
    OUTPUT_DIR.mkdir(exist_ok=True)
    # Start from the assignment folder so generated charts go to outputs/.
    os.chdir(BASE)
    model = OpenAIServerModel(model_id='gpt-4o-mini', api_key=api_key)
    agent = CodeAgent(
        tools=[load_happiness_data, summarize_column, compute_correlation, get_top_n_countries],
        model=model, instructions=SYSTEM_PROMPT,
        additional_authorized_imports=['pandas', 'matplotlib', 'matplotlib.pyplot', 'scipy.stats'],
        max_steps=8,
    )
    for query in QUERIES:
        print(f'\n--- Guided query: {query} ---')
        # Keep the DataFrame available to generated Python code.
        # The loading tool itself intentionally returns metadata only.
        if df is None:
            print(agent.run(query, reset=False))
        else:
            print(agent.run(query, reset=False, additional_args={'happiness_df': df}))
    print('Chart saved:', (OUTPUT_DIR/'happiness_by_region.png').exists())

    my_query_1 = 'Which five countries had the highest happiness_score in 2024?'
    print('\n--- My query 1:', my_query_1)
    print(agent.run(my_query_1, reset=False, additional_args={'happiness_df': df}))
    # Observation from first run: used get_top_n_countries to rank 2024.
    # Finland, Denmark, Iceland, Sweden, and Israel were the top five.

    my_query_2 = ('Calculate the average happiness_score for every year from 2015 to 2024 '
                  'and report the year with the highest mean. Use code if needed.')
    print('\n--- My query 2:', my_query_2)
    print(agent.run(my_query_2, reset=False, additional_args={'happiness_df': df}))
    # Observation from first run: the agent tried to make a DataFrame from
    # metadata and then averaged only the top 100 countries. That result
    # was not a valid all-country yearly average. Re-run after this fix
    # and document whether it now uses the full happiness_df.

# --- Task 5 Reflection ---

# 1. Correlation:
# The agent reported a Pearson correlation of 0.6313 between GDP
# per capita and happiness score, showing a moderately strong
# positive relationship. The p-value rounded to 0.0, indicating
# that the relationship was statistically significant.
# I thought the agent explained the results clearly.

# 2. What surprised me:
# The agent initially struggled to create the regional happiness
# chart because it confused the summary dictionary with the
# actual DataFrame. After I gave it access to the DataFrame,
# it successfully generated and saved the chart.
# I was surprised that a small change made such a big difference.
# It also correctly calculated that 2022 had the highest average
# happiness score, approximately 5.5542.

# 3. Additional tool:
# I would add a plot_happiness_trends() tool that automatically
# creates charts comparing happiness scores across years and
# regions. This would make visualization easier and reduce
# the amount of custom code the agent needs to generate.

if __name__ == '__main__':
    main()
