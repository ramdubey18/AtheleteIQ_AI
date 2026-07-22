# =============================================================================
# AthleteIQ AI – Intelligent Athlete Performance Analysis Assistant
# Built with Flask, IBM watsonx.ai Granite Models, Bootstrap 5
# Multi-Agent Architecture with RAG support
# =============================================================================

import os
import json
import re
from datetime import datetime
from flask import Flask, render_template_string, request, jsonify
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# =============================================================================
# Flask App Initialization
# =============================================================================
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "athleteiq-secret-key-2024")

# =============================================================================
# IBM watsonx.ai Configuration
# Read credentials from environment variables
# =============================================================================
WATSONX_API_KEY    = os.environ.get("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID = os.environ.get("WATSONX_PROJECT_ID", "")
WATSONX_URL        = os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

# =============================================================================
# IBM watsonx.ai – Core AI Engine
# Initialise the Granite model client
# =============================================================================
def get_watsonx_model():
    """Return a configured IBM watsonx.ai ModelInference instance (Granite 4)."""
    credentials = Credentials(
        url=WATSONX_URL,
        api_key=WATSONX_API_KEY,
    )
    client = APIClient(credentials)
    # ── IBM Granite 4 via the modern chat API ────────────────────────────────
    model = ModelInference(
        model_id="ibm/granite-4-h-small",
        api_client=client,
        project_id=WATSONX_PROJECT_ID,
        params={
            GenParams.MAX_NEW_TOKENS: 1024,
            GenParams.MIN_NEW_TOKENS: 50,
            GenParams.TEMPERATURE: 0.7,
            GenParams.REPETITION_PENALTY: 1.1,
        },
    )
    return model

# =============================================================================
# Reusable IBM watsonx.ai Inference Function
# All agents call this single function — uses the modern chat API
# =============================================================================
def generate_response(prompt: str) -> str:
    """
    Send a prompt to IBM watsonx.ai Granite 4 Model using the chat API
    and return the generated text.
    This is the central AI call used by all four agents.
    """
    try:
        # ── IBM watsonx.ai chat API call (Granite 4 / modern endpoint) ───────
        model = get_watsonx_model()
        messages = [{"role": "user", "content": prompt}]
        response = model.chat(messages=messages)
        # ── Extract text from chat response structure ─────────────────────────
        text = (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        return text.strip() if text else "No response generated."
    except Exception as e:
        return f"⚠️ IBM watsonx.ai Error: {str(e)}"

# =============================================================================
# RAG Knowledge Base – Simulated Athlete Data Repository
# In production this would be a vector store / sports database
# =============================================================================
ATHLETE_KNOWLEDGE_BASE = {
    "football": {
        "metrics": ["Goals", "Assists", "Pass Accuracy", "Distance Covered", "Sprint Speed", "Tackle Success Rate"],
        "benchmarks": {"Goals": "15-25/season", "Pass Accuracy": "80-92%", "Sprint Speed": "28-33 km/h"},
        "training_focus": ["Explosive Power", "Tactical Awareness", "Ball Control", "Stamina"],
    },
    "cricket": {
        "metrics": ["Batting Average", "Strike Rate", "Bowling Economy", "Wickets", "Fielding Efficiency"],
        "benchmarks": {"Batting Average": "35-55", "Strike Rate": "130-160 (T20)", "Bowling Economy": "6.0-8.5"},
        "training_focus": ["Footwork", "Power Hitting", "Spin Bowling", "Fitness & Agility"],
    },
    "basketball": {
        "metrics": ["Points Per Game", "Rebounds", "Assists", "Field Goal %", "3-Point %", "Defensive Rating"],
        "benchmarks": {"Points Per Game": "15-25", "Field Goal %": "45-55%", "Assists": "5-10"},
        "training_focus": ["Vertical Jump", "Court Vision", "Shooting Accuracy", "Defensive Footwork"],
    },
    "athletics": {
        "metrics": ["Sprint Time", "Long Jump Distance", "High Jump Height", "VO2 Max", "Lactate Threshold"],
        "benchmarks": {"100m Sprint": "9.8-10.5s (elite)", "VO2 Max": "65-80 ml/kg/min"},
        "training_focus": ["Speed Endurance", "Explosive Starts", "Technique Refinement", "Strength Training"],
    },
    "swimming": {
        "metrics": ["50m Split", "Stroke Rate", "Turn Time", "VO2 Max", "Heart Rate Recovery"],
        "benchmarks": {"50m Freestyle": "21-24s (elite)", "VO2 Max": "60-75 ml/kg/min"},
        "training_focus": ["Stroke Efficiency", "Turns & Starts", "Lactate Tolerance", "Dryland Strength"],
    },
    "tennis": {
        "metrics": ["First Serve %", "Second Serve Points Won", "Break Points Converted", "Winners", "Unforced Errors"],
        "benchmarks": {"First Serve %": "58-68%", "Break Points Converted": "40-55%"},
        "training_focus": ["Serve Mechanics", "Baseline Consistency", "Net Play", "Match Fitness"],
    },
}

def retrieve_athlete_context(sport: str, query: str) -> str:
    """
    RAG retrieval step: Pull relevant sport-specific context
    from the knowledge base before generating with IBM Granite.
    """
    sport_key = sport.lower() if sport.lower() in ATHLETE_KNOWLEDGE_BASE else "football"
    data = ATHLETE_KNOWLEDGE_BASE[sport_key]
    context = f"""
SPORT KNOWLEDGE BASE – {sport.upper()}
Key Performance Metrics: {', '.join(data['metrics'])}
Industry Benchmarks: {json.dumps(data['benchmarks'])}
Training Focus Areas: {', '.join(data['training_focus'])}
Query Context: {query}
"""
    return context

# =============================================================================
# AGENT 1 – Athlete Data Retrieval Agent
# Uses RAG: retrieve context → augment prompt → generate with IBM Granite
# =============================================================================
def athlete_data_agent(
    athlete_name: str,
    sport: str,
    team: str = "",
    position: str = "",
    season: str = "",
    competition: str = "",
    additional_info: str = "",
) -> str:
    """
    Agent 1: Retrieve and summarise athlete training records,
    match statistics, fitness metrics, and historical performance data.
    Implements RAG by augmenting the prompt with retrieved sport knowledge.
    """
    # ── RAG Step 1: Retrieve relevant context ────────────────────────────────
    query = f"{athlete_name} {sport} {position} {competition}"
    retrieved_context = retrieve_athlete_context(sport, query)

    # ── RAG Step 2: Augment prompt with retrieved knowledge ──────────────────
    prompt = f"""You are an expert sports data analyst and athlete performance specialist.
Using the retrieved athlete knowledge base below, generate a comprehensive athlete data profile.

{retrieved_context}

ATHLETE PROFILE REQUEST:
- Athlete Name: {athlete_name}
- Sport: {sport}
- Team/Club: {team if team else 'Not specified'}
- Playing Position: {position if position else 'Not specified'}
- Season: {season if season else 'Current Season'}
- Competition: {competition if competition else 'All Competitions'}
- Additional Information: {additional_info if additional_info else 'None'}

Generate a detailed athlete data report covering:
1. Athlete Overview & Background
2. Key Performance Statistics
3. Training Load & Workload Analysis
4. Fitness Assessment Summary
5. Competition Performance Record
6. Historical Performance Trends
7. Injury & Recovery Status
8. Comparative Performance vs Benchmarks
9. AI-Generated Athlete Profile Summary

Provide specific metrics, data points, and actionable insights suitable for coaches and performance analysts.
Format the response with clear sections and bullet points."""

    # ── IBM watsonx.ai call: Generate athlete profile using Granite Model ─────
    return generate_response(prompt)

# =============================================================================
# AGENT 2 – Performance Analysis Agent
# Analyses trends, strengths, weaknesses, and improvement opportunities
# =============================================================================
def performance_analysis_agent(
    athlete_name: str,
    sport: str,
    metrics: str,
    time_period: str = "",
    comparison_athlete: str = "",
    analysis_focus: str = "",
) -> str:
    """
    Agent 2: Analyse athlete performance metrics to identify trends,
    strengths, weaknesses, consistency, and areas for improvement.
    """
    # ── Retrieve sport benchmarks for contextual analysis ────────────────────
    sport_context = retrieve_athlete_context(sport, f"performance analysis {metrics}")

    # ── Build analysis prompt for IBM Granite Model ──────────────────────────
    prompt = f"""You are an elite sports performance scientist and data analyst specialising in athlete evaluation.

SPORT CONTEXT:
{sport_context}

PERFORMANCE ANALYSIS REQUEST:
- Athlete: {athlete_name}
- Sport: {sport}
- Performance Metrics Provided: {metrics}
- Analysis Period: {time_period if time_period else 'Last 12 months'}
- Comparison Athlete: {comparison_athlete if comparison_athlete else 'None (individual analysis)'}
- Analysis Focus: {analysis_focus if analysis_focus else 'Comprehensive performance review'}

Generate a comprehensive AI-powered performance analysis report covering:

1. PERFORMANCE SCORE (0-100 with justification)
2. TREND ANALYSIS
   - Upward trends (improving areas)
   - Downward trends (declining areas)
   - Stable performance indicators
3. STRENGTH ASSESSMENT
   - Top 3-5 performance strengths
   - Competitive advantages
4. WEAKNESS IDENTIFICATION
   - Key areas requiring improvement
   - Performance gaps vs benchmarks
5. CONSISTENCY ANALYSIS
   - Performance variability
   - Peak vs average performance comparison
6. WORKLOAD BALANCE EVALUATION
   - Training load assessment
   - Recovery adequacy
7. ATHLETE COMPARISON (if applicable)
8. IMPROVEMENT OPPORTUNITIES
   - Priority improvement areas
   - Expected performance gains
9. AI-GENERATED PERFORMANCE EVALUATION SUMMARY

Provide data-driven insights with specific recommendations. Be precise and professional."""

    # ── IBM watsonx.ai call: Generate performance analysis using Granite Model ─
    return generate_response(prompt)

# =============================================================================
# AGENT 3 – Training Recommendation Agent
# Generates personalised training plans and improvement strategies
# =============================================================================
def training_recommendation_agent(
    athlete_name: str,
    sport: str,
    fitness_level: str,
    goals: str,
    training_days: str,
    competition_schedule: str = "",
    improvement_areas: str = "",
    constraints: str = "",
) -> str:
    """
    Agent 3: Generate personalised training plans and fitness improvement
    strategies based on athlete performance patterns and fitness data.
    """
    # ── Retrieve sport-specific training context ──────────────────────────────
    sport_context = retrieve_athlete_context(sport, f"training plan {fitness_level} {goals}")

    # ── Build training recommendation prompt ──────────────────────────────────
    prompt = f"""You are a world-class strength & conditioning coach and sports performance specialist.

SPORT-SPECIFIC TRAINING CONTEXT:
{sport_context}

TRAINING PLAN REQUEST:
- Athlete: {athlete_name}
- Sport: {sport}
- Current Fitness Level: {fitness_level}
- Performance Goals: {goals}
- Available Training Days/Week: {training_days}
- Competition Schedule: {competition_schedule if competition_schedule else 'No immediate competitions'}
- Priority Improvement Areas: {improvement_areas if improvement_areas else 'General performance enhancement'}
- Constraints/Limitations: {constraints if constraints else 'None specified'}

Generate a comprehensive personalised training plan including:

1. TRAINING PHILOSOPHY & APPROACH
2. WEEKLY TRAINING PLAN
   - Day-by-day structured schedule
   - Session types and durations
   - Intensity levels (RPE scale)
3. STRENGTH & CONDITIONING PROGRAMME
   - Key exercises with sets/reps
   - Progression strategy
4. ENDURANCE IMPROVEMENT STRATEGY
   - Cardiovascular training protocols
   - Sport-specific conditioning
5. AGILITY & SPEED DEVELOPMENT
   - Drill recommendations
   - Technical exercises
6. RECOVERY PROTOCOL
   - Active recovery methods
   - Sleep & nutrition guidance
   - Mobility & flexibility routine
7. SKILL DEVELOPMENT EXERCISES
   - Sport-specific technical drills
8. INJURY PREVENTION PROGRAMME
   - Prehab exercises
   - Risk mitigation strategies
9. PERFORMANCE MILESTONES
   - 4-week targets
   - 12-week targets
10. AI-GENERATED PERSONALISED IMPROVEMENT PLAN SUMMARY

Make recommendations specific, actionable, and evidence-based."""

    # ── IBM watsonx.ai call: Generate training plan using Granite Model ───────
    return generate_response(prompt)

# =============================================================================
# AGENT 4 – Coaching Insight Agent
# Generates comprehensive coaching reports and executive summaries
# =============================================================================
def coaching_insight_agent(
    athlete_name: str,
    sport: str,
    performance_data: str,
    coaching_focus: str = "",
    report_type: str = "comprehensive",
    team_context: str = "",
) -> str:
    """
    Agent 4: Generate comprehensive coaching reports summarising athlete
    performance, progress, and future development opportunities.
    Produces explainable AI coaching insights for coaches and trainers.
    """
    # ── Retrieve sport-specific coaching context ──────────────────────────────
    sport_context = retrieve_athlete_context(sport, f"coaching insights {coaching_focus}")

    # ── Determine report depth based on type ─────────────────────────────────
    report_depth = {
        "executive": "concise executive summary (max 400 words)",
        "comprehensive": "detailed comprehensive report",
        "comparison": "athlete comparison and benchmarking report",
        "progress": "progress and development tracking report",
    }.get(report_type, "detailed comprehensive report")

    # ── Build coaching insight prompt ──────────────────────────────────────────
    prompt = f"""You are a highly experienced head coach and sports performance director with expertise in elite athlete development.

SPORT INTELLIGENCE CONTEXT:
{sport_context}

COACHING REPORT REQUEST:
- Athlete: {athlete_name}
- Sport: {sport}
- Performance Data & Notes: {performance_data}
- Coaching Focus: {coaching_focus if coaching_focus else 'Overall performance development'}
- Report Type: {report_depth}
- Team/Programme Context: {team_context if team_context else 'Individual athlete development'}

Generate a professional AI-powered coaching report including:

1. EXECUTIVE PERFORMANCE SUMMARY
   - Overall performance rating
   - Key achievements this period
   - Critical areas of concern

2. PERFORMANCE PROGRESS REPORT
   - Improvement vs previous period
   - Goal achievement status (% completion)
   - Notable milestones reached

3. STRENGTHS & COMPETITIVE ADVANTAGES
   - Detailed strength profile
   - Unique competitive differentiators

4. DEVELOPMENT AREAS
   - Prioritised improvement areas
   - Specific technical deficiencies
   - Mental/tactical gaps

5. FITNESS & PHYSICAL OVERVIEW
   - Current physical condition
   - Fitness trajectory
   - Load management assessment

6. STRATEGIC COACHING RECOMMENDATIONS
   - Immediate actions (next 4 weeks)
   - Medium-term focus (3 months)
   - Long-term development pathway

7. ATHLETE COMPARISON & BENCHMARKING
   - Performance vs elite standard
   - Peer comparison insights

8. RISK & WELLBEING ASSESSMENT
   - Overtraining indicators
   - Psychological readiness

9. GOAL SETTING FOR NEXT PERIOD
   - SMART performance targets

10. AI-GENERATED COACHING INSIGHTS SUMMARY
    - Explainable AI reasoning
    - Data-driven coaching conclusions

Write in professional coaching language suitable for performance staff, club management, and athlete reviews."""

    # ── IBM watsonx.ai call: Generate coaching report using Granite Model ─────
    return generate_response(prompt)

# =============================================================================
# Agent Orchestrator
# Routes user requests to the appropriate specialised agent
# =============================================================================
def orchestrate(agent_type: str, payload: dict) -> str:
    """
    Orchestrator function: Intelligently routes requests to the correct agent.
    agent_type options: 'data', 'analysis', 'training', 'coaching'
    """
    if agent_type == "data":
        return athlete_data_agent(
            athlete_name=payload.get("athlete_name", ""),
            sport=payload.get("sport", "Football"),
            team=payload.get("team", ""),
            position=payload.get("position", ""),
            season=payload.get("season", ""),
            competition=payload.get("competition", ""),
            additional_info=payload.get("additional_info", ""),
        )
    elif agent_type == "analysis":
        return performance_analysis_agent(
            athlete_name=payload.get("athlete_name", ""),
            sport=payload.get("sport", "Football"),
            metrics=payload.get("metrics", ""),
            time_period=payload.get("time_period", ""),
            comparison_athlete=payload.get("comparison_athlete", ""),
            analysis_focus=payload.get("analysis_focus", ""),
        )
    elif agent_type == "training":
        return training_recommendation_agent(
            athlete_name=payload.get("athlete_name", ""),
            sport=payload.get("sport", "Football"),
            fitness_level=payload.get("fitness_level", "Intermediate"),
            goals=payload.get("goals", ""),
            training_days=payload.get("training_days", "5"),
            competition_schedule=payload.get("competition_schedule", ""),
            improvement_areas=payload.get("improvement_areas", ""),
            constraints=payload.get("constraints", ""),
        )
    elif agent_type == "coaching":
        return coaching_insight_agent(
            athlete_name=payload.get("athlete_name", ""),
            sport=payload.get("sport", "Football"),
            performance_data=payload.get("performance_data", ""),
            coaching_focus=payload.get("coaching_focus", ""),
            report_type=payload.get("report_type", "comprehensive"),
            team_context=payload.get("team_context", ""),
        )
    else:
        return "⚠️ Unknown agent type. Please select a valid agent."

# =============================================================================
# HTML TEMPLATES
# All HTML is embedded via render_template_string (no separate files)
# =============================================================================

BASE_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ page_title }} | AthleteIQ AI</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet">
<style>
  :root {
    --primary:   #0a84ff;
    --secondary: #30d158;
    --accent:    #ff9f0a;
    --danger:    #ff453a;
    --dark:      #0d1117;
    --darker:    #080c12;
    --card-bg:   #161b22;
    --border:    #30363d;
    --text:      #e6edf3;
    --muted:     #8b949e;
    --sidebar-w: 260px;
  }
  * { box-sizing: border-box; }
  body {
    background: var(--dark);
    color: var(--text);
    font-family: -apple-system, "Segoe UI", system-ui, sans-serif;
    margin: 0; padding: 0;
    min-height: 100vh;
  }
  /* ── Sidebar ── */
  .sidebar {
    position: fixed; top: 0; left: 0;
    width: var(--sidebar-w); height: 100vh;
    background: var(--darker);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column;
    overflow-y: auto; z-index: 1000;
    transition: transform .3s ease;
  }
  .sidebar-brand {
    padding: 1.4rem 1.2rem 1rem;
    border-bottom: 1px solid var(--border);
  }
  .sidebar-brand .logo-icon {
    width: 40px; height: 40px;
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    border-radius: 10px;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 1.2rem; margin-right: .6rem;
  }
  .sidebar-brand span { font-size: 1.15rem; font-weight: 700; color: var(--text); }
  .sidebar-brand small { display: block; color: var(--muted); font-size: .7rem; margin-top: .15rem; }
  .sidebar-section { padding: .8rem 1rem .3rem; color: var(--muted); font-size: .7rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
  .sidebar-nav { list-style: none; margin: 0; padding: 0 .6rem; }
  .sidebar-nav li a {
    display: flex; align-items: center; gap: .7rem;
    padding: .65rem .9rem; border-radius: 8px;
    color: var(--muted); text-decoration: none;
    font-size: .88rem; font-weight: 500;
    transition: all .2s;
  }
  .sidebar-nav li a:hover, .sidebar-nav li a.active {
    background: rgba(10,132,255,.12);
    color: var(--primary);
  }
  .sidebar-nav li a i { font-size: 1rem; width: 20px; text-align: center; }
  .sidebar-footer { margin-top: auto; padding: 1rem; border-top: 1px solid var(--border); font-size: .72rem; color: var(--muted); }
  .sidebar-footer .ibm-badge {
    background: rgba(10,132,255,.1);
    border: 1px solid rgba(10,132,255,.3);
    border-radius: 6px; padding: .3rem .6rem;
    font-size: .7rem; color: var(--primary); display: inline-block; margin-bottom: .4rem;
  }
  /* ── Main Content ── */
  .main-content { margin-left: var(--sidebar-w); min-height: 100vh; display: flex; flex-direction: column; }
  .top-bar {
    background: var(--darker); border-bottom: 1px solid var(--border);
    padding: .8rem 1.8rem; display: flex; align-items: center; justify-content: space-between;
    position: sticky; top: 0; z-index: 900;
  }
  .top-bar h1 { font-size: 1.15rem; font-weight: 700; margin: 0; color: var(--text); }
  .top-bar .breadcrumb { margin: 0; background: none; padding: 0; font-size: .8rem; }
  .top-bar .breadcrumb-item { color: var(--muted); }
  .top-bar .breadcrumb-item.active { color: var(--primary); }
  .top-bar .breadcrumb-item + .breadcrumb-item::before { color: var(--border); }
  .status-pill {
    background: rgba(48,209,88,.12); color: var(--secondary);
    border: 1px solid rgba(48,209,88,.3); border-radius: 20px;
    padding: .2rem .75rem; font-size: .72rem; font-weight: 600;
  }
  .page-body { padding: 1.8rem; flex: 1; }
  /* ── Cards ── */
  .iq-card {
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 14px; padding: 1.4rem; transition: border-color .2s, transform .2s;
  }
  .iq-card:hover { border-color: var(--primary); transform: translateY(-2px); }
  .iq-card .card-icon {
    width: 48px; height: 48px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; margin-bottom: 1rem;
  }
  .icon-blue   { background: rgba(10,132,255,.15);  color: var(--primary); }
  .icon-green  { background: rgba(48,209,88,.15);   color: var(--secondary); }
  .icon-orange { background: rgba(255,159,10,.15);  color: var(--accent); }
  .icon-red    { background: rgba(255,69,58,.15);   color: var(--danger); }
  .icon-purple { background: rgba(191,90,242,.15);  color: #bf5af2; }
  .icon-teal   { background: rgba(100,210,255,.15); color: #64d2ff; }
  .iq-card h5 { font-size: .95rem; font-weight: 700; color: var(--text); margin-bottom: .4rem; }
  .iq-card p  { font-size: .82rem; color: var(--muted); margin: 0; }
  /* ── Stat Cards ── */
  .stat-card {
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.1rem 1.3rem;
  }
  .stat-card .stat-label { font-size: .72rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }
  .stat-card .stat-value { font-size: 1.7rem; font-weight: 800; color: var(--text); line-height: 1.2; }
  .stat-card .stat-delta { font-size: .78rem; margin-top: .25rem; }
  .delta-up   { color: var(--secondary); }
  .delta-down { color: var(--danger); }
  /* ── Forms ── */
  .iq-label { font-size: .8rem; font-weight: 600; color: var(--muted); margin-bottom: .35rem; letter-spacing: .04em; }
  .iq-input, .iq-select, .iq-textarea {
    background: var(--darker) !important; border: 1px solid var(--border) !important;
    color: var(--text) !important; border-radius: 8px !important;
    font-size: .87rem !important; padding: .55rem .9rem !important;
  }
  .iq-input:focus, .iq-select:focus, .iq-textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(10,132,255,.15) !important;
    outline: none !important;
  }
  .iq-textarea { min-height: 90px; resize: vertical; }
  select.iq-select option { background: var(--darker); }
  /* ── Buttons ── */
  .btn-iq-primary {
    background: var(--primary); color: #fff; border: none;
    border-radius: 8px; padding: .6rem 1.4rem; font-size: .88rem; font-weight: 600;
    cursor: pointer; transition: all .2s; display: inline-flex; align-items: center; gap: .5rem;
  }
  .btn-iq-primary:hover { background: #0070d9; transform: translateY(-1px); }
  .btn-iq-secondary {
    background: transparent; color: var(--muted);
    border: 1px solid var(--border); border-radius: 8px;
    padding: .6rem 1.2rem; font-size: .88rem; font-weight: 500;
    cursor: pointer; transition: all .2s;
  }
  .btn-iq-secondary:hover { border-color: var(--muted); color: var(--text); }
  /* ── AI Result Box ── */
  .ai-result {
    background: var(--darker); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.4rem; margin-top: 1.2rem;
    display: none;
  }
  .ai-result.show { display: block; }
  .ai-result-header {
    display: flex; align-items: center; gap: .6rem;
    margin-bottom: 1rem; padding-bottom: .8rem;
    border-bottom: 1px solid var(--border);
  }
  .ai-result-header .agent-badge {
    background: rgba(10,132,255,.15); color: var(--primary);
    border: 1px solid rgba(10,132,255,.3); border-radius: 6px;
    padding: .2rem .6rem; font-size: .7rem; font-weight: 700;
  }
  .ai-result pre {
    color: var(--text); white-space: pre-wrap; word-break: break-word;
    font-size: .85rem; line-height: 1.7; margin: 0;
    font-family: -apple-system, "Segoe UI", system-ui, sans-serif;
  }
  /* ── Loading Spinner ── */
  .iq-spinner {
    display: none; align-items: center; gap: .8rem;
    padding: 1.2rem; color: var(--muted); font-size: .88rem;
  }
  .iq-spinner.show { display: flex; }
  .spinner-ring {
    width: 22px; height: 22px;
    border: 2px solid var(--border); border-top-color: var(--primary);
    border-radius: 50%; animation: spin .8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  /* ── Charts (SVG placeholders) ── */
  .chart-container {
    background: var(--darker); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.2rem; position: relative;
  }
  .chart-title { font-size: .82rem; font-weight: 700; color: var(--muted); margin-bottom: .8rem; text-transform: uppercase; letter-spacing: .05em; }
  /* ── Hero Banner ── */
  .hero-banner {
    background: linear-gradient(135deg, #0a1628 0%, #0d1117 50%, #0a1628 100%);
    border: 1px solid var(--border); border-radius: 16px;
    padding: 2.5rem 2rem; position: relative; overflow: hidden; margin-bottom: 1.8rem;
  }
  .hero-banner::before {
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(10,132,255,.12) 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-banner::after {
    content: ''; position: absolute; bottom: -80px; left: 40%;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(48,209,88,.07) 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-banner h2 { font-size: 1.6rem; font-weight: 800; margin-bottom: .5rem; }
  .hero-banner p  { color: var(--muted); font-size: .92rem; max-width: 560px; margin-bottom: 1.2rem; }
  /* ── Agent Pipeline ── */
  .pipeline {
    display: flex; align-items: center; gap: 0; margin: 1rem 0;
    flex-wrap: wrap;
  }
  .pipeline-step {
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 10px; padding: .6rem 1rem;
    font-size: .78rem; font-weight: 600; color: var(--text);
    display: flex; align-items: center; gap: .4rem;
  }
  .pipeline-arrow { color: var(--muted); padding: 0 .4rem; font-size: .9rem; }
  /* ── Tabs ── */
  .iq-tabs { border-bottom: 1px solid var(--border); margin-bottom: 1.5rem; display: flex; gap: .3rem; }
  .iq-tab-btn {
    background: none; border: none; color: var(--muted);
    padding: .6rem 1.1rem; font-size: .85rem; font-weight: 600;
    border-bottom: 2px solid transparent; cursor: pointer; transition: all .2s;
  }
  .iq-tab-btn.active, .iq-tab-btn:hover { color: var(--primary); border-bottom-color: var(--primary); }
  .iq-tab-pane { display: none; }
  .iq-tab-pane.active { display: block; }
  /* ── Table ── */
  .iq-table { width: 100%; border-collapse: collapse; font-size: .84rem; }
  .iq-table th { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; font-weight: 600; padding: .7rem 1rem; border-bottom: 1px solid var(--border); text-align: left; }
  .iq-table td { padding: .75rem 1rem; border-bottom: 1px solid rgba(48,54,61,.5); color: var(--text); }
  .iq-table tr:hover td { background: rgba(10,132,255,.04); }
  /* ── Progress Bar ── */
  .iq-progress { height: 6px; background: var(--border); border-radius: 3px; overflow: hidden; margin-top: .4rem; }
  .iq-progress-bar { height: 100%; border-radius: 3px; transition: width .4s ease; }
  /* ── Misc ── */
  .section-title { font-size: 1rem; font-weight: 700; color: var(--text); margin-bottom: 1rem; display: flex; align-items: center; gap: .5rem; }
  .section-title i { color: var(--primary); }
  .divider { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }
  .badge-sport {
    background: rgba(10,132,255,.12); color: var(--primary);
    border: 1px solid rgba(10,132,255,.25); border-radius: 20px;
    padding: .2rem .65rem; font-size: .72rem; font-weight: 600;
  }
  @media (max-width: 768px) {
    .sidebar { transform: translateX(-100%); }
    .sidebar.open { transform: translateX(0); }
    .main-content { margin-left: 0; }
  }
  /* Scrollbar */
  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: var(--darker); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
</head>
<body>

<!-- ══════════════════════════════════════════════════════════════
     SIDEBAR NAVIGATION
═══════════════════════════════════════════════════════════════ -->
<nav class="sidebar" id="sidebar">
  <div class="sidebar-brand">
    <div style="display:flex;align-items:center;">
      <div class="logo-icon"><i class="bi bi-activity" style="color:#fff;"></i></div>
      <div>
        <span>AthleteIQ AI</span>
        <small>Powered by IBM Granite</small>
      </div>
    </div>
  </div>

  <div class="sidebar-section">Main</div>
  <ul class="sidebar-nav">
    <li><a href="/" class="{{ 'active' if active_page == 'home' }}"><i class="bi bi-house-door"></i> Home</a></li>
    <li><a href="/about" class="{{ 'active' if active_page == 'about' }}"><i class="bi bi-info-circle"></i> About</a></li>
  </ul>

  <div class="sidebar-section">AI Agents</div>
  <ul class="sidebar-nav">
    <li><a href="/athlete-data" class="{{ 'active' if active_page == 'data' }}">
      <i class="bi bi-database"></i> Athlete Data Center</a></li>
    <li><a href="/performance" class="{{ 'active' if active_page == 'performance' }}">
      <i class="bi bi-graph-up-arrow"></i> Performance Analyzer</a></li>
    <li><a href="/training" class="{{ 'active' if active_page == 'training' }}">
      <i class="bi bi-lightning-charge"></i> Training Advisor</a></li>
    <li><a href="/coaching" class="{{ 'active' if active_page == 'coaching' }}">
      <i class="bi bi-clipboard2-pulse"></i> Coaching Dashboard</a></li>
  </ul>

  <div class="sidebar-section">Analytics</div>
  <ul class="sidebar-nav">
    <li><a href="/coaching#comparison"><i class="bi bi-people"></i> Athlete Comparison</a></li>
    <li><a href="/coaching#trends"><i class="bi bi-bar-chart-line"></i> Performance Trends</a></li>
    <li><a href="/training#recovery"><i class="bi bi-heart-pulse"></i> Recovery Tracker</a></li>
  </ul>

  <div class="sidebar-footer">
    <div class="ibm-badge"><i class="bi bi-cpu"></i> IBM watsonx.ai</div><br>
    <span>Granite-13B-Instruct-v2</span><br>
    <span style="font-size:.65rem;">Multi-Agent • RAG • Agentic AI</span>
  </div>
</nav>

<!-- ══════════════════════════════════════════════════════════════
     MAIN CONTENT
═══════════════════════════════════════════════════════════════ -->
<div class="main-content">
  <div class="top-bar">
    <div>
      <h1>{{ page_title }}</h1>
      <nav aria-label="breadcrumb">
        <ol class="breadcrumb">
          <li class="breadcrumb-item">AthleteIQ AI</li>
          <li class="breadcrumb-item active">{{ page_title }}</li>
        </ol>
      </nav>
    </div>
    <div class="d-flex align-items-center gap-3">
      <span class="status-pill"><i class="bi bi-circle-fill" style="font-size:.5rem;"></i> IBM Granite Active</span>
      <button class="btn-iq-secondary d-md-none" onclick="document.getElementById('sidebar').classList.toggle('open')">
        <i class="bi bi-list"></i>
      </button>
    </div>
  </div>

  <div class="page-body">
    {{ content | safe }}
  </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
// ── Tab switcher ──────────────────────────────────────────────────────────────
function switchTab(tabId, btn) {
  document.querySelectorAll('.iq-tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.iq-tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
}

// ── Generic AI form submit ────────────────────────────────────────────────────
function submitAgent(formId, endpoint, resultId, spinnerId) {
  const form = document.getElementById(formId);
  const data = {};
  new FormData(form).forEach((v, k) => data[k] = v);

  document.getElementById(spinnerId).classList.add('show');
  document.getElementById(resultId).classList.remove('show');

  fetch(endpoint, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data)
  })
  .then(r => r.json())
  .then(json => {
    document.getElementById(spinnerId).classList.remove('show');
    const box = document.getElementById(resultId);
    box.querySelector('pre').textContent = json.result || json.error || 'No response.';
    box.classList.add('show');
  })
  .catch(err => {
    document.getElementById(spinnerId).classList.remove('show');
    const box = document.getElementById(resultId);
    box.querySelector('pre').textContent = 'Error: ' + err;
    box.classList.add('show');
  });
}

// ── Draw SVG bar chart ────────────────────────────────────────────────────────
function drawBarChart(svgId, labels, values, color) {
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const W = svg.clientWidth || 400, H = 140;
  const max = Math.max(...values) || 1;
  const bw = (W - 40) / labels.length - 8;
  let html = '';
  labels.forEach((lbl, i) => {
    const h = ((values[i] / max) * (H - 30)) || 2;
    const x = 20 + i * ((W - 40) / labels.length);
    const y = H - 20 - h;
    html += `<rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="3" fill="${color}" opacity=".85"/>`;
    html += `<text x="${x + bw/2}" y="${H - 4}" text-anchor="middle" font-size="9" fill="#8b949e">${lbl}</text>`;
    html += `<text x="${x + bw/2}" y="${y - 4}" text-anchor="middle" font-size="9" fill="#e6edf3">${values[i]}</text>`;
  });
  svg.innerHTML = html;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
}

// ── Draw SVG line chart ───────────────────────────────────────────────────────
function drawLineChart(svgId, labels, values, color) {
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const W = svg.clientWidth || 400, H = 140;
  const max = Math.max(...values) || 1;
  const step = (W - 40) / (labels.length - 1);
  const pts = values.map((v, i) => [20 + i * step, H - 20 - ((v / max) * (H - 30))]);
  let path = pts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0] + ',' + p[1]).join(' ');
  let fill = pts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0] + ',' + p[1]).join(' ') +
             ` L${pts[pts.length-1][0]},${H-20} L20,${H-20} Z`;
  let html = `<defs><linearGradient id="lg${svgId}" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="${color}" stop-opacity=".3"/>
    <stop offset="100%" stop-color="${color}" stop-opacity="0"/>
  </linearGradient></defs>`;
  html += `<path d="${fill}" fill="url(#lg${svgId})"/>`;
  html += `<path d="${path}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>`;
  pts.forEach((p, i) => {
    html += `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="${color}"/>`;
    html += `<text x="${p[0]}" y="${H-4}" text-anchor="middle" font-size="9" fill="#8b949e">${labels[i]}</text>`;
  });
  svg.innerHTML = html;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
}

// ── Draw radar (spider) chart ─────────────────────────────────────────────────
function drawRadar(svgId, labels, values) {
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const S = 200, cx = 100, cy = 100, R = 75;
  const n = labels.length;
  const ang = i => (Math.PI * 2 * i / n) - Math.PI / 2;
  const pt  = (i, r) => [cx + r * Math.cos(ang(i)), cy + r * Math.sin(ang(i))];
  let html = '';
  [0.25,0.5,0.75,1].forEach(f => {
    const ps = labels.map((_,i) => pt(i, R*f).join(',')).join(' ');
    html += `<polygon points="${ps}" fill="none" stroke="#30363d" stroke-width="1"/>`;
  });
  labels.forEach((_,i) => {
    const p = pt(i, R);
    html += `<line x1="${cx}" y1="${cy}" x2="${p[0]}" y2="${p[1]}" stroke="#30363d" stroke-width="1"/>`;
  });
  const dpts = values.map((v,i) => pt(i, R * Math.min(v/100, 1)).join(',')).join(' ');
  html += `<polygon points="${dpts}" fill="rgba(10,132,255,.25)" stroke="#0a84ff" stroke-width="2"/>`;
  labels.forEach((lbl,i) => {
    const p = pt(i, R + 16);
    html += `<text x="${p[0]}" y="${p[1]}" text-anchor="middle" font-size="9" fill="#8b949e">${lbl}</text>`;
  });
  values.forEach((v,i) => {
    const p = pt(i, R * Math.min(v/100, 1));
    html += `<circle cx="${p[0]}" cy="${p[1]}" r="3" fill="#0a84ff"/>`;
  });
  svg.innerHTML = html;
  svg.setAttribute('viewBox', `0 0 ${S} ${S}`);
}

// ── Initialise all charts on load ─────────────────────────────────────────────
window.addEventListener('load', () => {
  drawLineChart('chart-perf-trend', ['Aug','Sep','Oct','Nov','Dec','Jan'], [62,68,71,74,78,82], '#0a84ff');
  drawBarChart ('chart-workload',   ['Mon','Tue','Wed','Thu','Fri','Sat'], [65,80,55,90,70,40], '#30d158');
  drawLineChart('chart-fitness',    ['Wk1','Wk2','Wk3','Wk4','Wk5','Wk6'], [55,60,63,67,72,75], '#ff9f0a');
  drawBarChart ('chart-goals',      ['Speed','Strength','Endurance','Agility','Recovery'], [78,65,82,70,88], '#bf5af2');
  drawRadar    ('chart-radar',      ['Speed','Power','Endurance','Agility','Technique','Mental'], [82,70,88,74,65,78]);
  drawBarChart ('chart-compare',    ['Athlete A','Athlete B','Athlete C','Athlete D'], [82,75,68,90], '#ff9f0a');
});
</script>
</body>
</html>
"""

# =============================================================================
# HOME PAGE
# =============================================================================
HOME_CONTENT = """
<div class="hero-banner">
  <div class="row align-items-center">
    <div class="col-lg-8">
      <div class="d-flex align-items-center gap-2 mb-3">
        <span class="badge-sport">Multi-Agent AI</span>
        <span class="badge-sport">IBM Granite</span>
        <span class="badge-sport">RAG</span>
      </div>
      <h2 class="mb-2" style="background:linear-gradient(90deg,#e6edf3,#0a84ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        AthleteIQ AI<br>Performance Intelligence Platform
      </h2>
      <p>An AI-powered multi-agent system that transforms athlete performance data into actionable coaching insights using IBM watsonx.ai Granite Models and Retrieval-Augmented Generation.</p>
      <div class="d-flex gap-2 flex-wrap">
        <a href="/athlete-data"  class="btn-iq-primary"><i class="bi bi-database"></i> Explore Athlete Data</a>
        <a href="/performance"   class="btn-iq-secondary">View Performance Analysis</a>
      </div>
    </div>
    <div class="col-lg-4 d-none d-lg-flex justify-content-center" style="font-size:5rem;opacity:.15;">
      <i class="bi bi-activity"></i>
    </div>
  </div>
</div>

<!-- Stats Row -->
<div class="row g-3 mb-4">
  <div class="col-6 col-md-3">
    <div class="stat-card">
      <div class="stat-label">AI Agents</div>
      <div class="stat-value" style="color:#0a84ff;">4</div>
      <div class="stat-delta delta-up"><i class="bi bi-cpu"></i> Specialised</div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="stat-card">
      <div class="stat-label">Sports Supported</div>
      <div class="stat-value" style="color:#30d158;">6+</div>
      <div class="stat-delta delta-up"><i class="bi bi-trophy"></i> Multi-sport</div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="stat-card">
      <div class="stat-label">AI Model</div>
      <div class="stat-value" style="font-size:1rem;padding-top:.5rem;color:#ff9f0a;">Granite</div>
      <div class="stat-delta delta-up"><i class="bi bi-stars"></i> IBM 13B Instruct</div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="stat-card">
      <div class="stat-label">Architecture</div>
      <div class="stat-value" style="font-size:.9rem;padding-top:.5rem;color:#bf5af2;">Agentic</div>
      <div class="stat-delta delta-up"><i class="bi bi-diagram-3"></i> RAG + Orchestrator</div>
    </div>
  </div>
</div>

<!-- Agent Cards -->
<div class="section-title"><i class="bi bi-grid-3x3-gap"></i> AI Agent Suite</div>
<div class="row g-3 mb-4">
  <div class="col-md-6 col-lg-3">
    <a href="/athlete-data" style="text-decoration:none;">
      <div class="iq-card h-100">
        <div class="card-icon icon-blue"><i class="bi bi-database-fill-gear"></i></div>
        <h5>Agent 1 · Data Retrieval</h5>
        <p>Retrieve athlete records, match stats, training logs, fitness reports, and historical data using RAG.</p>
        <div class="mt-3" style="font-size:.75rem;color:#0a84ff;font-weight:600;">RAG · Data Mining →</div>
      </div>
    </a>
  </div>
  <div class="col-md-6 col-lg-3">
    <a href="/performance" style="text-decoration:none;">
      <div class="iq-card h-100">
        <div class="card-icon icon-green"><i class="bi bi-graph-up-arrow"></i></div>
        <h5>Agent 2 · Performance Analysis</h5>
        <p>Identify trends, strengths, weaknesses, workload balance, and AI-generated performance evaluations.</p>
        <div class="mt-3" style="font-size:.75rem;color:#30d158;font-weight:600;">Trend Analysis · Scoring →</div>
      </div>
    </a>
  </div>
  <div class="col-md-6 col-lg-3">
    <a href="/training" style="text-decoration:none;">
      <div class="iq-card h-100">
        <div class="card-icon icon-orange"><i class="bi bi-lightning-charge-fill"></i></div>
        <h5>Agent 3 · Training Advisor</h5>
        <p>Generate personalised training plans, recovery protocols, skill development, and injury prevention strategies.</p>
        <div class="mt-3" style="font-size:.75rem;color:#ff9f0a;font-weight:600;">Training Plans · Recovery →</div>
      </div>
    </a>
  </div>
  <div class="col-md-6 col-lg-3">
    <a href="/coaching" style="text-decoration:none;">
      <div class="iq-card h-100">
        <div class="card-icon icon-purple"><i class="bi bi-clipboard2-pulse-fill"></i></div>
        <h5>Agent 4 · Coaching Insights</h5>
        <p>Produce comprehensive coaching reports, progress summaries, executive briefings, and athlete comparisons.</p>
        <div class="mt-3" style="font-size:.75rem;color:#bf5af2;font-weight:600;">Reports · Insights →</div>
      </div>
    </a>
  </div>
</div>

<!-- RAG Pipeline -->
<div class="section-title"><i class="bi bi-diagram-3"></i> RAG + Agentic Workflow</div>
<div class="iq-card mb-4">
  <div class="pipeline">
    <div class="pipeline-step"><i class="bi bi-person-badge" style="color:#0a84ff;"></i> User Query</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><i class="bi bi-diagram-3" style="color:#30d158;"></i> Orchestrator</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><i class="bi bi-search" style="color:#ff9f0a;"></i> RAG Retrieve</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><i class="bi bi-cpu" style="color:#bf5af2;"></i> IBM Granite</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><i class="bi bi-file-earmark-text" style="color:#64d2ff;"></i> AI Report</div>
  </div>
  <p style="color:var(--muted);font-size:.82rem;margin-top:.8rem;margin-bottom:0;">
    Each user request is intelligently routed by the orchestrator to the appropriate specialised agent.
    The RAG layer retrieves sport-specific knowledge before augmenting the IBM Granite prompt for accurate, contextual responses.
  </p>
</div>

<!-- Intro Charts Row -->
<div class="section-title"><i class="bi bi-bar-chart-line"></i> Platform Analytics Overview</div>
<div class="row g-3">
  <div class="col-md-6">
    <div class="chart-container">
      <div class="chart-title"><i class="bi bi-graph-up" style="color:#0a84ff;"></i> Performance Trend</div>
      <svg id="chart-perf-trend" width="100%" height="140"></svg>
    </div>
  </div>
  <div class="col-md-6">
    <div class="chart-container">
      <div class="chart-title"><i class="bi bi-bar-chart" style="color:#30d158;"></i> Weekly Workload</div>
      <svg id="chart-workload" width="100%" height="140"></svg>
    </div>
  </div>
</div>
"""

# =============================================================================
# ATHLETE DATA CENTER PAGE
# =============================================================================
ATHLETE_DATA_CONTENT = """
<div class="hero-banner" style="padding:1.8rem;">
  <div class="d-flex align-items-center gap-3 mb-2">
    <div class="card-icon icon-blue" style="width:42px;height:42px;font-size:1.2rem;"><i class="bi bi-database-fill-gear"></i></div>
    <div>
      <h2 style="font-size:1.3rem;margin:0;">Agent 1 · Athlete Data Retrieval</h2>
      <p style="margin:0;font-size:.82rem;color:var(--muted);">RAG-powered athlete statistics, training records, and fitness data retrieval using IBM Granite</p>
    </div>
  </div>
</div>

<div class="row g-4">
  <!-- Form -->
  <div class="col-lg-5">
    <div class="iq-card">
      <div class="section-title"><i class="bi bi-search"></i> Athlete Search</div>
      <form id="data-form">
        <div class="mb-3">
          <div class="iq-label">Athlete Name *</div>
          <input name="athlete_name" class="form-control iq-input" placeholder="e.g. Marcus Johnson" required>
        </div>
        <div class="mb-3">
          <div class="iq-label">Sport *</div>
          <select name="sport" class="form-select iq-select">
            <option>Football</option><option>Cricket</option><option>Basketball</option>
            <option>Athletics</option><option>Swimming</option><option>Tennis</option>
            <option>Rugby</option><option>Cycling</option><option>Triathlon</option>
          </select>
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <div class="iq-label">Team / Club</div>
            <input name="team" class="form-control iq-input" placeholder="e.g. City FC">
          </div>
          <div class="col-6">
            <div class="iq-label">Position</div>
            <input name="position" class="form-control iq-input" placeholder="e.g. Midfielder">
          </div>
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <div class="iq-label">Season</div>
            <input name="season" class="form-control iq-input" placeholder="e.g. 2024-25">
          </div>
          <div class="col-6">
            <div class="iq-label">Competition</div>
            <input name="competition" class="form-control iq-input" placeholder="e.g. Premier League">
          </div>
        </div>
        <div class="mb-3">
          <div class="iq-label">Additional Context</div>
          <textarea name="additional_info" class="form-control iq-textarea" placeholder="Include training logs, fitness concerns, or specific data requests..."></textarea>
        </div>
        <button type="button" class="btn-iq-primary w-100"
          onclick="submitAgent('data-form','/api/athlete-data','data-result','data-spinner')">
          <i class="bi bi-cpu"></i> Retrieve Athlete Data via IBM Granite
        </button>
      </form>
      <div class="iq-spinner mt-3" id="data-spinner">
        <div class="spinner-ring"></div> IBM Granite is retrieving athlete data...
      </div>
    </div>
  </div>

  <!-- Result + sample metrics -->
  <div class="col-lg-7">
    <!-- Sample KPI Cards -->
    <div class="row g-2 mb-3">
      <div class="col-4"><div class="stat-card text-center">
        <div class="stat-label">Sessions</div>
        <div class="stat-value" style="color:#0a84ff;font-size:1.4rem;">248</div>
        <div class="stat-delta delta-up">This Season</div>
      </div></div>
      <div class="col-4"><div class="stat-card text-center">
        <div class="stat-label">Avg Score</div>
        <div class="stat-value" style="color:#30d158;font-size:1.4rem;">7.8</div>
        <div class="stat-delta delta-up">↑ +0.4 vs last</div>
      </div></div>
      <div class="col-4"><div class="stat-card text-center">
        <div class="stat-label">Injury Days</div>
        <div class="stat-value" style="color:#ff453a;font-size:1.4rem;">12</div>
        <div class="stat-delta delta-down">↓ -8 improved</div>
      </div></div>
    </div>

    <!-- Fitness Metrics Table -->
    <div class="iq-card mb-3">
      <div class="section-title"><i class="bi bi-table"></i> Sample Fitness Metrics</div>
      <table class="iq-table">
        <thead><tr><th>Metric</th><th>Value</th><th>Benchmark</th><th>Status</th></tr></thead>
        <tbody>
          <tr><td>Sprint Speed</td><td>31.2 km/h</td><td>28-33 km/h</td><td><span style="color:#30d158;font-size:.75rem;font-weight:700;">✓ On Target</span></td></tr>
          <tr><td>VO₂ Max</td><td>58 ml/kg/min</td><td>55-65</td><td><span style="color:#30d158;font-size:.75rem;font-weight:700;">✓ Good</span></td></tr>
          <tr><td>Pass Accuracy</td><td>83%</td><td>80-92%</td><td><span style="color:#30d158;font-size:.75rem;font-weight:700;">✓ On Target</span></td></tr>
          <tr><td>Recovery Rate</td><td>72%</td><td>75-85%</td><td><span style="color:#ff9f0a;font-size:.75rem;font-weight:700;">⚠ Improve</span></td></tr>
          <tr><td>Injury Risk</td><td>Low</td><td>Low-Med</td><td><span style="color:#30d158;font-size:.75rem;font-weight:700;">✓ Low Risk</span></td></tr>
        </tbody>
      </table>
    </div>

    <!-- AI Result Box -->
    <div class="ai-result" id="data-result">
      <div class="ai-result-header">
        <i class="bi bi-cpu" style="color:#0a84ff;"></i>
        <span style="font-weight:700;font-size:.9rem;">IBM Granite · Athlete Data Report</span>
        <span class="agent-badge">Agent 1 · RAG</span>
      </div>
      <pre></pre>
    </div>
  </div>
</div>
"""

# =============================================================================
# PERFORMANCE ANALYZER PAGE
# =============================================================================
PERFORMANCE_CONTENT = """
<div class="hero-banner" style="padding:1.8rem;">
  <div class="d-flex align-items-center gap-3 mb-2">
    <div class="card-icon icon-green" style="width:42px;height:42px;font-size:1.2rem;"><i class="bi bi-graph-up-arrow"></i></div>
    <div>
      <h2 style="font-size:1.3rem;margin:0;">Agent 2 · Performance Analyzer</h2>
      <p style="margin:0;font-size:.82rem;color:var(--muted);">AI-powered trend analysis, performance scoring, strengths & weaknesses using IBM Granite</p>
    </div>
  </div>
</div>

<div class="row g-4">
  <div class="col-lg-5">
    <div class="iq-card">
      <div class="section-title"><i class="bi bi-sliders"></i> Analysis Parameters</div>
      <form id="perf-form">
        <div class="mb-3">
          <div class="iq-label">Athlete Name *</div>
          <input name="athlete_name" class="form-control iq-input" placeholder="e.g. Sarah Williams" required>
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <div class="iq-label">Sport *</div>
            <select name="sport" class="form-select iq-select">
              <option>Football</option><option>Cricket</option><option>Basketball</option>
              <option>Athletics</option><option>Swimming</option><option>Tennis</option>
            </select>
          </div>
          <div class="col-6">
            <div class="iq-label">Analysis Period</div>
            <select name="time_period" class="form-select iq-select">
              <option>Last 3 months</option><option>Last 6 months</option>
              <option>Last 12 months</option><option>Full Season</option>
            </select>
          </div>
        </div>
        <div class="mb-3">
          <div class="iq-label">Performance Metrics & Data *</div>
          <textarea name="metrics" class="form-control iq-textarea"
            placeholder="e.g. Goals: 12, Assists: 8, Pass accuracy: 84%, Distance: 11km avg, Sprint speed: 30.5 km/h, Recovery score: 72%..." required></textarea>
        </div>
        <div class="mb-3">
          <div class="iq-label">Comparison Athlete (optional)</div>
          <input name="comparison_athlete" class="form-control iq-input" placeholder="e.g. Alex Martinez">
        </div>
        <div class="mb-3">
          <div class="iq-label">Analysis Focus</div>
          <select name="analysis_focus" class="form-select iq-select">
            <option value="">Comprehensive Review</option>
            <option>Endurance &amp; Fitness</option>
            <option>Technical Performance</option>
            <option>Workload Balance</option>
            <option>Tactical Effectiveness</option>
            <option>Recovery &amp; Wellbeing</option>
          </select>
        </div>
        <button type="button" class="btn-iq-primary w-100"
          onclick="submitAgent('perf-form','/api/performance','perf-result','perf-spinner')">
          <i class="bi bi-graph-up-arrow"></i> Analyse with IBM Granite
        </button>
      </form>
      <div class="iq-spinner mt-3" id="perf-spinner">
        <div class="spinner-ring"></div> Analysing performance data...
      </div>
    </div>
  </div>

  <div class="col-lg-7">
    <!-- Charts -->
    <div class="row g-3 mb-3">
      <div class="col-6">
        <div class="chart-container">
          <div class="chart-title"><i class="bi bi-graph-up" style="color:#30d158;"></i> Performance Trend</div>
          <svg id="chart-perf-trend" width="100%" height="130"></svg>
        </div>
      </div>
      <div class="col-6">
        <div class="chart-container" style="display:flex;flex-direction:column;align-items:center;">
          <div class="chart-title" style="align-self:flex-start;"><i class="bi bi-crosshair" style="color:#bf5af2;"></i> Skill Radar</div>
          <svg id="chart-radar" width="200" height="200"></svg>
        </div>
      </div>
    </div>

    <!-- Performance Scores -->
    <div class="iq-card mb-3">
      <div class="section-title"><i class="bi bi-award"></i> Current Performance Profile</div>
      <div class="row g-3">
        <div class="col-6">
          <div style="font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:.4rem;">SPEED</div>
          <div class="d-flex align-items-center gap-2">
            <div class="iq-progress flex-grow-1"><div class="iq-progress-bar" style="width:82%;background:#0a84ff;"></div></div>
            <span style="font-size:.78rem;font-weight:700;">82</span>
          </div>
        </div>
        <div class="col-6">
          <div style="font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:.4rem;">ENDURANCE</div>
          <div class="d-flex align-items-center gap-2">
            <div class="iq-progress flex-grow-1"><div class="iq-progress-bar" style="width:88%;background:#30d158;"></div></div>
            <span style="font-size:.78rem;font-weight:700;">88</span>
          </div>
        </div>
        <div class="col-6">
          <div style="font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:.4rem;">STRENGTH</div>
          <div class="d-flex align-items-center gap-2">
            <div class="iq-progress flex-grow-1"><div class="iq-progress-bar" style="width:70%;background:#ff9f0a;"></div></div>
            <span style="font-size:.78rem;font-weight:700;">70</span>
          </div>
        </div>
        <div class="col-6">
          <div style="font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:.4rem;">AGILITY</div>
          <div class="d-flex align-items-center gap-2">
            <div class="iq-progress flex-grow-1"><div class="iq-progress-bar" style="width:74%;background:#bf5af2;"></div></div>
            <span style="font-size:.78rem;font-weight:700;">74</span>
          </div>
        </div>
        <div class="col-6">
          <div style="font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:.4rem;">TECHNIQUE</div>
          <div class="d-flex align-items-center gap-2">
            <div class="iq-progress flex-grow-1"><div class="iq-progress-bar" style="width:65%;background:#64d2ff;"></div></div>
            <span style="font-size:.78rem;font-weight:700;">65</span>
          </div>
        </div>
        <div class="col-6">
          <div style="font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:.4rem;">RECOVERY</div>
          <div class="d-flex align-items-center gap-2">
            <div class="iq-progress flex-grow-1"><div class="iq-progress-bar" style="width:78%;background:#ff453a;"></div></div>
            <span style="font-size:.78rem;font-weight:700;">78</span>
          </div>
        </div>
      </div>
    </div>

    <div class="ai-result" id="perf-result">
      <div class="ai-result-header">
        <i class="bi bi-cpu" style="color:#30d158;"></i>
        <span style="font-weight:700;font-size:.9rem;">IBM Granite · Performance Analysis</span>
        <span class="agent-badge" style="background:rgba(48,209,88,.12);color:#30d158;border-color:rgba(48,209,88,.3);">Agent 2 · Analysis</span>
      </div>
      <pre></pre>
    </div>
  </div>
</div>
"""

# =============================================================================
# TRAINING ADVISOR PAGE
# =============================================================================
TRAINING_CONTENT = """
<div class="hero-banner" style="padding:1.8rem;">
  <div class="d-flex align-items-center gap-3 mb-2">
    <div class="card-icon icon-orange" style="width:42px;height:42px;font-size:1.2rem;"><i class="bi bi-lightning-charge-fill"></i></div>
    <div>
      <h2 style="font-size:1.3rem;margin:0;">Agent 3 · Training Advisor</h2>
      <p style="margin:0;font-size:.82rem;color:var(--muted);">Personalised training plans, recovery protocols, and performance improvement strategies</p>
    </div>
  </div>
</div>

<div class="row g-4">
  <div class="col-lg-5">
    <div class="iq-card">
      <div class="section-title"><i class="bi bi-clipboard-check"></i> Training Plan Request</div>
      <form id="training-form">
        <div class="row g-2 mb-3">
          <div class="col-6">
            <div class="iq-label">Athlete Name *</div>
            <input name="athlete_name" class="form-control iq-input" placeholder="e.g. Jordan Lee" required>
          </div>
          <div class="col-6">
            <div class="iq-label">Sport *</div>
            <select name="sport" class="form-select iq-select">
              <option>Football</option><option>Cricket</option><option>Basketball</option>
              <option>Athletics</option><option>Swimming</option><option>Tennis</option>
            </select>
          </div>
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <div class="iq-label">Fitness Level</div>
            <select name="fitness_level" class="form-select iq-select">
              <option>Beginner</option><option selected>Intermediate</option>
              <option>Advanced</option><option>Elite</option>
            </select>
          </div>
          <div class="col-6">
            <div class="iq-label">Training Days/Week</div>
            <select name="training_days" class="form-select iq-select">
              <option>3</option><option>4</option><option selected>5</option>
              <option>6</option><option>7</option>
            </select>
          </div>
        </div>
        <div class="mb-3">
          <div class="iq-label">Performance Goals *</div>
          <textarea name="goals" class="form-control iq-textarea"
            placeholder="e.g. Increase sprint speed by 10%, improve endurance for 90 min match fitness, reduce injury risk..." required></textarea>
        </div>
        <div class="mb-3">
          <div class="iq-label">Priority Improvement Areas</div>
          <input name="improvement_areas" class="form-control iq-input" placeholder="e.g. Agility, upper body strength, recovery">
        </div>
        <div class="mb-3">
          <div class="iq-label">Competition Schedule</div>
          <input name="competition_schedule" class="form-control iq-input" placeholder="e.g. Major tournament in 8 weeks">
        </div>
        <div class="mb-3">
          <div class="iq-label">Constraints / Limitations</div>
          <input name="constraints" class="form-control iq-input" placeholder="e.g. Minor knee injury, limited gym access">
        </div>
        <button type="button" class="btn-iq-primary w-100"
          onclick="submitAgent('training-form','/api/training','training-result','training-spinner')">
          <i class="bi bi-lightning-charge"></i> Generate Training Plan with IBM Granite
        </button>
      </form>
      <div class="iq-spinner mt-3" id="training-spinner">
        <div class="spinner-ring"></div> Building personalised training plan...
      </div>
    </div>
  </div>

  <div class="col-lg-7" id="recovery">
    <!-- Weekly Plan Preview -->
    <div class="iq-card mb-3">
      <div class="section-title"><i class="bi bi-calendar3-week"></i> Sample Weekly Training Structure</div>
      <table class="iq-table">
        <thead><tr><th>Day</th><th>Session Type</th><th>Duration</th><th>Intensity</th></tr></thead>
        <tbody>
          <tr><td><b>Monday</b></td><td>Strength & Conditioning</td><td>75 min</td><td><span style="color:#ff9f0a;font-weight:700;">High (RPE 8)</span></td></tr>
          <tr><td><b>Tuesday</b></td><td>Technical / Skill Drills</td><td>90 min</td><td><span style="color:#30d158;font-weight:700;">Moderate (RPE 6)</span></td></tr>
          <tr><td><b>Wednesday</b></td><td>Active Recovery + Mobility</td><td>45 min</td><td><span style="color:#0a84ff;font-weight:700;">Low (RPE 3)</span></td></tr>
          <tr><td><b>Thursday</b></td><td>Speed &amp; Agility</td><td>80 min</td><td><span style="color:#ff9f0a;font-weight:700;">High (RPE 8)</span></td></tr>
          <tr><td><b>Friday</b></td><td>Tactical &amp; Game Play</td><td>100 min</td><td><span style="color:#ff453a;font-weight:700;">Max (RPE 9)</span></td></tr>
          <tr><td><b>Saturday</b></td><td>Endurance Run</td><td>60 min</td><td><span style="color:#30d158;font-weight:700;">Moderate (RPE 6)</span></td></tr>
          <tr><td><b>Sunday</b></td><td>Full Rest / Mental Recovery</td><td>—</td><td><span style="color:var(--muted);font-weight:700;">Rest</span></td></tr>
        </tbody>
      </table>
    </div>

    <!-- Training Charts -->
    <div class="row g-3 mb-3">
      <div class="col-6">
        <div class="chart-container">
          <div class="chart-title"><i class="bi bi-activity" style="color:#ff9f0a;"></i> Fitness Progression</div>
          <svg id="chart-fitness" width="100%" height="130"></svg>
        </div>
      </div>
      <div class="col-6">
        <div class="chart-container">
          <div class="chart-title"><i class="bi bi-trophy" style="color:#bf5af2;"></i> Goal Progress</div>
          <svg id="chart-goals" width="100%" height="130"></svg>
        </div>
      </div>
    </div>

    <div class="ai-result" id="training-result">
      <div class="ai-result-header">
        <i class="bi bi-cpu" style="color:#ff9f0a;"></i>
        <span style="font-weight:700;font-size:.9rem;">IBM Granite · Personalised Training Plan</span>
        <span class="agent-badge" style="background:rgba(255,159,10,.12);color:#ff9f0a;border-color:rgba(255,159,10,.3);">Agent 3 · Training</span>
      </div>
      <pre></pre>
    </div>
  </div>
</div>
"""

# =============================================================================
# COACHING DASHBOARD PAGE
# =============================================================================
COACHING_CONTENT = """
<div class="hero-banner" style="padding:1.8rem;">
  <div class="d-flex align-items-center gap-3 mb-2">
    <div class="card-icon icon-purple" style="width:42px;height:42px;font-size:1.2rem;"><i class="bi bi-clipboard2-pulse-fill"></i></div>
    <div>
      <h2 style="font-size:1.3rem;margin:0;">Agent 4 · Coaching Intelligence Dashboard</h2>
      <p style="margin:0;font-size:.82rem;color:var(--muted);">Comprehensive coaching reports, athlete comparison, and executive performance briefings</p>
    </div>
  </div>
</div>

<!-- Dashboard Tabs -->
<div class="iq-tabs" id="trends">
  <button class="iq-tab-btn active" onclick="switchTab('tab-report',this)"><i class="bi bi-file-earmark-text"></i> Coaching Report</button>
  <button class="iq-tab-btn" onclick="switchTab('tab-compare',this)"><i class="bi bi-people"></i> Athlete Comparison</button>
  <button class="iq-tab-btn" onclick="switchTab('tab-overview',this)"><i class="bi bi-speedometer2"></i> Analytics Overview</button>
</div>

<!-- Tab 1: Coaching Report -->
<div class="iq-tab-pane active" id="tab-report">
  <div class="row g-4">
    <div class="col-lg-5">
      <div class="iq-card">
        <div class="section-title"><i class="bi bi-file-person"></i> Coaching Report Request</div>
        <form id="coaching-form">
          <div class="row g-2 mb-3">
            <div class="col-6">
              <div class="iq-label">Athlete Name *</div>
              <input name="athlete_name" class="form-control iq-input" placeholder="e.g. David Chen" required>
            </div>
            <div class="col-6">
              <div class="iq-label">Sport *</div>
              <select name="sport" class="form-select iq-select">
                <option>Football</option><option>Cricket</option><option>Basketball</option>
                <option>Athletics</option><option>Swimming</option><option>Tennis</option>
              </select>
            </div>
          </div>
          <div class="mb-3">
            <div class="iq-label">Performance Data & Notes *</div>
            <textarea name="performance_data" class="form-control iq-textarea"
              placeholder="Describe recent performance, key metrics, observations, match results, fitness data, training notes..." required></textarea>
          </div>
          <div class="row g-2 mb-3">
            <div class="col-6">
              <div class="iq-label">Report Type</div>
              <select name="report_type" class="form-select iq-select">
                <option value="comprehensive">Comprehensive</option>
                <option value="executive">Executive Summary</option>
                <option value="progress">Progress Report</option>
                <option value="comparison">Comparison Report</option>
              </select>
            </div>
            <div class="col-6">
              <div class="iq-label">Coaching Focus</div>
              <input name="coaching_focus" class="form-control iq-input" placeholder="e.g. Tactical development">
            </div>
          </div>
          <div class="mb-3">
            <div class="iq-label">Team / Programme Context</div>
            <input name="team_context" class="form-control iq-input" placeholder="e.g. Academy squad, pre-season phase">
          </div>
          <button type="button" class="btn-iq-primary w-100"
            onclick="submitAgent('coaching-form','/api/coaching','coaching-result','coaching-spinner')">
            <i class="bi bi-clipboard2-pulse"></i> Generate Coaching Report with IBM Granite
          </button>
        </form>
        <div class="iq-spinner mt-3" id="coaching-spinner">
          <div class="spinner-ring"></div> Generating coaching insights...
        </div>
      </div>
    </div>

    <div class="col-lg-7">
      <!-- KPI Summary Cards -->
      <div class="row g-2 mb-3">
        <div class="col-3"><div class="stat-card text-center">
          <div class="stat-label">Form</div>
          <div class="stat-value" style="color:#30d158;font-size:1.4rem;">A+</div>
          <div class="stat-delta delta-up">Excellent</div>
        </div></div>
        <div class="col-3"><div class="stat-card text-center">
          <div class="stat-label">Fitness</div>
          <div class="stat-value" style="color:#0a84ff;font-size:1.4rem;">87</div>
          <div class="stat-delta delta-up">↑ +5</div>
        </div></div>
        <div class="col-3"><div class="stat-card text-center">
          <div class="stat-label">Goals Met</div>
          <div class="stat-value" style="color:#ff9f0a;font-size:1.4rem;">3/4</div>
          <div class="stat-delta delta-up">75%</div>
        </div></div>
        <div class="col-3"><div class="stat-card text-center">
          <div class="stat-label">Risk</div>
          <div class="stat-value" style="color:#30d158;font-size:1.4rem;">Low</div>
          <div class="stat-delta delta-up">Healthy</div>
        </div></div>
      </div>

      <!-- Performance Trend -->
      <div class="chart-container mb-3">
        <div class="chart-title"><i class="bi bi-graph-up" style="color:#bf5af2;"></i> Season Performance Trend</div>
        <svg id="chart-perf-trend" width="100%" height="130"></svg>
      </div>

      <div class="ai-result" id="coaching-result">
        <div class="ai-result-header">
          <i class="bi bi-cpu" style="color:#bf5af2;"></i>
          <span style="font-weight:700;font-size:.9rem;">IBM Granite · Coaching Report</span>
          <span class="agent-badge" style="background:rgba(191,90,242,.12);color:#bf5af2;border-color:rgba(191,90,242,.3);">Agent 4 · Coaching</span>
        </div>
        <pre></pre>
      </div>
    </div>
  </div>
</div>

<!-- Tab 2: Athlete Comparison -->
<div class="iq-tab-pane" id="tab-compare">
  <div class="row g-4">
    <div class="col-lg-5">
      <div class="iq-card">
        <div class="section-title"><i class="bi bi-people-fill"></i> Athlete Comparison</div>
        <form id="compare-form">
          <div class="mb-3">
            <div class="iq-label">Athlete A *</div>
            <input name="athlete_name" class="form-control iq-input" placeholder="e.g. Marcus Johnson" required>
          </div>
          <div class="mb-3">
            <div class="iq-label">Sport</div>
            <select name="sport" class="form-select iq-select">
              <option>Football</option><option>Cricket</option><option>Basketball</option>
              <option>Athletics</option><option>Swimming</option><option>Tennis</option>
            </select>
          </div>
          <div class="mb-3">
            <div class="iq-label">Athlete A — Performance Data</div>
            <textarea name="performance_data" class="form-control iq-textarea"
              placeholder="Stats, metrics, and performance notes for Athlete A..." required></textarea>
          </div>
          <div class="mb-3">
            <div class="iq-label">Coaching Focus</div>
            <input name="coaching_focus" class="form-control iq-input" value="Athlete comparison and benchmarking">
          </div>
          <input type="hidden" name="report_type" value="comparison">
          <button type="button" class="btn-iq-primary w-100"
            onclick="submitAgent('compare-form','/api/coaching','compare-result','compare-spinner')">
            <i class="bi bi-bar-chart-steps"></i> Compare with IBM Granite
          </button>
        </form>
        <div class="iq-spinner mt-3" id="compare-spinner">
          <div class="spinner-ring"></div> Generating comparison analysis...
        </div>
      </div>
    </div>

    <div class="col-lg-7">
      <div class="chart-container mb-3">
        <div class="chart-title"><i class="bi bi-bar-chart" style="color:#ff9f0a;"></i> Athlete Performance Comparison</div>
        <svg id="chart-compare" width="100%" height="140"></svg>
      </div>
      <div class="row g-2 mb-3">
        <div class="col-6">
          <div class="chart-container">
            <div class="chart-title" style="text-align:center;"><i class="bi bi-crosshair" style="color:#0a84ff;"></i> Athlete A Profile</div>
            <svg id="chart-radar" width="200" height="200" style="display:block;margin:auto;"></svg>
          </div>
        </div>
        <div class="col-6">
          <div class="chart-container">
            <div class="chart-title" style="text-align:center;"><i class="bi bi-crosshair" style="color:#30d158;"></i> Elite Benchmark</div>
            <svg id="chart-radar-b" width="200" height="200" style="display:block;margin:auto;"></svg>
          </div>
        </div>
      </div>
      <div class="ai-result" id="compare-result">
        <div class="ai-result-header">
          <i class="bi bi-cpu" style="color:#ff9f0a;"></i>
          <span style="font-weight:700;font-size:.9rem;">IBM Granite · Athlete Comparison Report</span>
          <span class="agent-badge" style="background:rgba(255,159,10,.12);color:#ff9f0a;border-color:rgba(255,159,10,.3);">Agent 4 · Compare</span>
        </div>
        <pre></pre>
      </div>
    </div>
  </div>
</div>

<!-- Tab 3: Analytics Overview -->
<div class="iq-tab-pane" id="tab-overview">
  <div class="row g-3">
    <div class="col-md-8">
      <div class="chart-container mb-3">
        <div class="chart-title"><i class="bi bi-bar-chart-line" style="color:#0a84ff;"></i> Squad Performance Trend</div>
        <svg id="chart-perf-trend" width="100%" height="150"></svg>
      </div>
      <div class="row g-3">
        <div class="col-6">
          <div class="chart-container">
            <div class="chart-title"><i class="bi bi-activity" style="color:#30d158;"></i> Weekly Workload</div>
            <svg id="chart-workload" width="100%" height="130"></svg>
          </div>
        </div>
        <div class="col-6">
          <div class="chart-container">
            <div class="chart-title"><i class="bi bi-trophy" style="color:#ff9f0a;"></i> Goal Achievement</div>
            <svg id="chart-goals" width="100%" height="130"></svg>
          </div>
        </div>
      </div>
    </div>
    <div class="col-md-4">
      <div class="iq-card mb-3">
        <div class="section-title"><i class="bi bi-bar-chart-steps"></i> Team Metrics</div>
        <table class="iq-table">
          <tbody>
            <tr><td style="color:var(--muted);font-size:.78rem;">Avg Fitness Score</td><td style="font-weight:700;color:#30d158;">83.4</td></tr>
            <tr><td style="color:var(--muted);font-size:.78rem;">Training Compliance</td><td style="font-weight:700;color:#0a84ff;">91%</td></tr>
            <tr><td style="color:var(--muted);font-size:.78rem;">Injury Incidents</td><td style="font-weight:700;color:#ff453a;">3</td></tr>
            <tr><td style="color:var(--muted);font-size:.78rem;">Peak Performers</td><td style="font-weight:700;color:#ff9f0a;">5</td></tr>
            <tr><td style="color:var(--muted);font-size:.78rem;">At-Risk Athletes</td><td style="font-weight:700;color:#ff453a;">2</td></tr>
            <tr><td style="color:var(--muted);font-size:.78rem;">Goals On Track</td><td style="font-weight:700;color:#30d158;">78%</td></tr>
          </tbody>
        </table>
      </div>
      <div class="chart-container">
        <div class="chart-title" style="text-align:center;"><i class="bi bi-crosshair" style="color:#bf5af2;"></i> Squad Skill Profile</div>
        <svg id="chart-radar" width="200" height="200" style="display:block;margin:auto;"></svg>
      </div>
    </div>
  </div>
</div>

<script>
// Init extra comparison radar on load
window.addEventListener('load', () => {
  drawRadar('chart-radar-b', ['Speed','Power','Endurance','Agility','Technique','Mental'], [90,85,92,88,87,91]);
});
</script>
"""

# =============================================================================
# ABOUT PAGE
# =============================================================================
ABOUT_CONTENT = """
<div class="hero-banner" style="padding:2rem;">
  <h2>About AthleteIQ AI</h2>
  <p>An open-source AI-powered Athlete Performance Analysis platform built for IBM Hackathons, SkillsBuild showcases, Sports Science presentations, and AI exhibitions.</p>
</div>

<div class="row g-4 mb-4">
  <div class="col-md-6">
    <div class="iq-card h-100">
      <div class="card-icon icon-blue"><i class="bi bi-cpu-fill"></i></div>
      <h5>IBM watsonx.ai Integration</h5>
      <p>All AI inference is powered by IBM's <strong style="color:var(--text);">Granite-13B-Instruct-v2</strong> model via the ibm-watsonx-ai Python SDK.
      A single reusable <code style="color:#0a84ff;background:rgba(10,132,255,.1);padding:.1rem .4rem;border-radius:4px;">generate_response()</code>
      function handles all agent calls with consistent parameters.</p>
    </div>
  </div>
  <div class="col-md-6">
    <div class="iq-card h-100">
      <div class="card-icon icon-green"><i class="bi bi-diagram-3-fill"></i></div>
      <h5>Multi-Agent Architecture</h5>
      <p>Four specialised AI agents each handle a distinct phase of athlete performance analysis — Data Retrieval, Performance Analysis, Training Recommendations, and Coaching Insights. An <strong style="color:var(--text);">orchestrator</strong> routes requests intelligently.</p>
    </div>
  </div>
  <div class="col-md-6">
    <div class="iq-card h-100">
      <div class="card-icon icon-orange"><i class="bi bi-search-heart-fill"></i></div>
      <h5>Retrieval-Augmented Generation (RAG)</h5>
      <p>Before calling IBM Granite, each agent performs a <strong style="color:var(--text);">retrieval step</strong> against a sport-specific knowledge base containing benchmarks, metrics, and training principles. This enriched context is prepended to the prompt, improving accuracy and specificity.</p>
    </div>
  </div>
  <div class="col-md-6">
    <div class="iq-card h-100">
      <div class="card-icon icon-purple"><i class="bi bi-shield-check-fill"></i></div>
      <h5>Explainable AI Coaching</h5>
      <p>All agent prompts are structured to produce <strong style="color:var(--text);">explainable, section-based outputs</strong> — performance scores with justifications, prioritised recommendations, and SMART goal frameworks — making AI decisions transparent for coaches and athletes.</p>
    </div>
  </div>
</div>

<!-- Architecture Flow -->
<div class="section-title"><i class="bi bi-diagram-3"></i> System Architecture</div>
<div class="iq-card mb-4">
  <div class="row g-3">
    <div class="col-md-3 text-center">
      <div style="background:rgba(10,132,255,.1);border:1px solid rgba(10,132,255,.25);border-radius:12px;padding:1rem;">
        <i class="bi bi-person-circle" style="font-size:2rem;color:#0a84ff;"></i>
        <div style="font-size:.82rem;font-weight:700;margin-top:.5rem;color:var(--text);">User Interface</div>
        <div style="font-size:.72rem;color:var(--muted);">Flask + Bootstrap 5<br>4 Feature Pages</div>
      </div>
    </div>
    <div class="col-md-3 text-center">
      <div style="background:rgba(48,209,88,.1);border:1px solid rgba(48,209,88,.25);border-radius:12px;padding:1rem;">
        <i class="bi bi-diagram-3" style="font-size:2rem;color:#30d158;"></i>
        <div style="font-size:.82rem;font-weight:700;margin-top:.5rem;color:var(--text);">Orchestrator</div>
        <div style="font-size:.72rem;color:var(--muted);">Routes requests to<br>specialised agents</div>
      </div>
    </div>
    <div class="col-md-3 text-center">
      <div style="background:rgba(255,159,10,.1);border:1px solid rgba(255,159,10,.25);border-radius:12px;padding:1rem;">
        <i class="bi bi-search" style="font-size:2rem;color:#ff9f0a;"></i>
        <div style="font-size:.82rem;font-weight:700;margin-top:.5rem;color:var(--text);">RAG Layer</div>
        <div style="font-size:.72rem;color:var(--muted);">Sport KB retrieval<br>Context augmentation</div>
      </div>
    </div>
    <div class="col-md-3 text-center">
      <div style="background:rgba(191,90,242,.1);border:1px solid rgba(191,90,242,.25);border-radius:12px;padding:1rem;">
        <i class="bi bi-cpu" style="font-size:2rem;color:#bf5af2;"></i>
        <div style="font-size:.82rem;font-weight:700;margin-top:.5rem;color:var(--text);">IBM Granite</div>
        <div style="font-size:.72rem;color:var(--muted);">granite-4-h-small<br>via watsonx.ai</div>
      </div>
    </div>
  </div>
</div>

<!-- Agents Table -->
<div class="section-title"><i class="bi bi-table"></i> Agent Reference</div>
<div class="iq-card">
  <table class="iq-table">
    <thead>
      <tr><th>Agent</th><th>Function</th><th>RAG</th><th>IBM Granite Use</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><span style="color:#0a84ff;font-weight:700;">Agent 1</span><br><small style="color:var(--muted);">Data Retrieval</small></td>
        <td><code>athlete_data_agent()</code></td>
        <td><span style="color:#30d158;font-weight:700;">✓ Yes</span></td>
        <td>Athlete profile summary, data synthesis</td>
      </tr>
      <tr>
        <td><span style="color:#30d158;font-weight:700;">Agent 2</span><br><small style="color:var(--muted);">Performance Analysis</small></td>
        <td><code>performance_analysis_agent()</code></td>
        <td><span style="color:#30d158;font-weight:700;">✓ Yes</span></td>
        <td>Trend analysis, scoring, strength/weakness</td>
      </tr>
      <tr>
        <td><span style="color:#ff9f0a;font-weight:700;">Agent 3</span><br><small style="color:var(--muted);">Training Advisor</small></td>
        <td><code>training_recommendation_agent()</code></td>
        <td><span style="color:#30d158;font-weight:700;">✓ Yes</span></td>
        <td>Personalised plans, injury prevention</td>
      </tr>
      <tr>
        <td><span style="color:#bf5af2;font-weight:700;">Agent 4</span><br><small style="color:var(--muted);">Coaching Insights</small></td>
        <td><code>coaching_insight_agent()</code></td>
        <td><span style="color:#30d158;font-weight:700;">✓ Yes</span></td>
        <td>Coaching reports, executive summaries</td>
      </tr>
    </tbody>
  </table>
</div>
"""

# =============================================================================
# FLASK ROUTES
# =============================================================================

@app.route("/")
def home():
    return render_template_string(
        BASE_TEMPLATE,
        page_title="Home",
        active_page="home",
        content=HOME_CONTENT,
    )

@app.route("/athlete-data")
def athlete_data_page():
    return render_template_string(
        BASE_TEMPLATE,
        page_title="Athlete Data Center",
        active_page="data",
        content=ATHLETE_DATA_CONTENT,
    )

@app.route("/performance")
def performance_page():
    return render_template_string(
        BASE_TEMPLATE,
        page_title="Performance Analyzer",
        active_page="performance",
        content=PERFORMANCE_CONTENT,
    )

@app.route("/training")
def training_page():
    return render_template_string(
        BASE_TEMPLATE,
        page_title="Training Advisor",
        active_page="training",
        content=TRAINING_CONTENT,
    )

@app.route("/coaching")
def coaching_page():
    return render_template_string(
        BASE_TEMPLATE,
        page_title="Coaching Dashboard",
        active_page="coaching",
        content=COACHING_CONTENT,
    )

@app.route("/about")
def about_page():
    return render_template_string(
        BASE_TEMPLATE,
        page_title="About",
        active_page="about",
        content=ABOUT_CONTENT,
    )

# =============================================================================
# API ENDPOINTS – Agent Orchestrator entry points
# =============================================================================

@app.route("/api/athlete-data", methods=["POST"])
def api_athlete_data():
    """API endpoint → Agent 1: Athlete Data Retrieval (RAG)"""
    payload = request.get_json(force=True)
    # ── Route through orchestrator → athlete_data_agent() ────────────────────
    result = orchestrate("data", payload)
    return jsonify({"result": result, "agent": "Athlete Data Retrieval", "model": "ibm/granite-4-h-small"})

@app.route("/api/performance", methods=["POST"])
def api_performance():
    """API endpoint → Agent 2: Performance Analysis"""
    payload = request.get_json(force=True)
    # ── Route through orchestrator → performance_analysis_agent() ────────────
    result = orchestrate("analysis", payload)
    return jsonify({"result": result, "agent": "Performance Analysis", "model": "ibm/granite-4-h-small"})

@app.route("/api/training", methods=["POST"])
def api_training():
    """API endpoint → Agent 3: Training Recommendation"""
    payload = request.get_json(force=True)
    # ── Route through orchestrator → training_recommendation_agent() ─────────
    result = orchestrate("training", payload)
    return jsonify({"result": result, "agent": "Training Recommendation", "model": "ibm/granite-4-h-small"})

@app.route("/api/coaching", methods=["POST"])
def api_coaching():
    """API endpoint → Agent 4: Coaching Insight"""
    payload = request.get_json(force=True)
    # ── Route through orchestrator → coaching_insight_agent() ────────────────
    result = orchestrate("coaching", payload)
    return jsonify({"result": result, "agent": "Coaching Insight", "model": "ibm/granite-4-h-small"})

# =============================================================================
# Application Entry Point
# =============================================================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 60)
    print("  AthleteIQ AI - Intelligent Athlete Performance Assistant")
    print("  Powered by IBM watsonx.ai Granite Models")
    print("=" * 60)
    print(f"  WATSONX_API_KEY    : {'[SET]' if WATSONX_API_KEY    else '[NOT SET] - add to environment'}")
    print(f"  WATSONX_PROJECT_ID : {'[SET]' if WATSONX_PROJECT_ID else '[NOT SET] - add to environment'}")
    print(f"  WATSONX_URL        : {WATSONX_URL}")
    print("=" * 60)
    print("  Starting Flask server at http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
