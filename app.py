"""
Media Mix Modeling (MMM) Educational App
=========================================
A comprehensive Streamlit application that teaches the mechanics of 
Media Mix Modeling using PyMC, explained in both statistical and marketing terms.

Author: Levett Kwong with AI Assistance (Zero Shot)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PAGE CONFIG & STYLING
# =============================================================================
st.set_page_config(
    page_title="MMM Educational Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0.5rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2E5077;
        border-bottom: 2px solid #4A90A4;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
    }
    .stats-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .marketing-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .concept-card {
        background: #f8f9fa;
        border-left: 4px solid #4A90A4;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }
    .formula-box {
        background: #1a1a2e;
        color: #00ff88;
        padding: 1rem;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA SCHEMA DEFINITION
# =============================================================================
@dataclass
class MMMDataSchema:
    """
    Comprehensive data schema for Media Mix Modeling.
    Documents each field with its purpose, statistical role, and marketing interpretation.
    """
    
    schema_definition: Dict = None
    
    def __post_init__(self):
        self.schema_definition = {
            # =====================================================================
            # REQUIRED FIELDS
            # =====================================================================
            "date": {
                "type": "datetime",
                "required": True,
                "example": "2024-01-01",
                "description": "Time period identifier (daily, weekly, monthly)",
                "stats_rationale": "Enables time-series modeling, seasonality detection, and trend decomposition. Forms the index for temporal autocorrelation analysis.",
                "marketing_rationale": "Tracks campaign timing, allows attribution across customer journey touchpoints, and enables seasonal budget optimization.",
                "validation": "Must be continuous with no gaps; weekly granularity recommended for stability"
            },
            "revenue": {
                "type": "float",
                "required": True,
                "example": 150000.00,
                "description": "Total revenue/sales for the period (dependent variable)",
                "stats_rationale": "The response variable (Y) in regression. Log-transformation often applied for multiplicative effects and variance stabilization.",
                "marketing_rationale": "The ultimate business outcome we're trying to explain and optimize. Can be revenue, conversions, leads, or any KPI.",
                "validation": "Must be positive; check for outliers from promotions or anomalies"
            },
            
            # =====================================================================
            # MEDIA SPEND VARIABLES (Treatment Variables)
            # =====================================================================
            "tv_spend": {
                "type": "float",
                "required": True,
                "example": 50000.00,
                "description": "Television advertising spend",
                "stats_rationale": "Predictor variable requiring adstock transformation due to lagged effects. Typically shows strong diminishing returns (saturation).",
                "marketing_rationale": "Brand-building channel with broad reach. Effects persist 2-8 weeks (carryover). High baseline impact but expensive.",
                "transformation": "adstock + saturation (Hill function)"
            },
            "digital_spend": {
                "type": "float", 
                "required": True,
                "example": 30000.00,
                "description": "Digital advertising spend (paid search, display, programmatic)",
                "stats_rationale": "Often shows faster decay rates in adstock. May have interaction effects with TV (synergy). Less saturation than traditional media.",
                "marketing_rationale": "Performance channel with measurable clicks/conversions. Effects are more immediate (1-2 weeks). Easier to optimize in-flight.",
                "transformation": "adstock + saturation"
            },
            "social_spend": {
                "type": "float",
                "required": True,
                "example": 15000.00,
                "description": "Social media advertising spend",
                "stats_rationale": "May require separate organic vs paid decomposition. Viral effects can create non-linear response patterns.",
                "marketing_rationale": "Engagement-focused channel. Blends brand and performance. Audience targeting enables personalization.",
                "transformation": "adstock + saturation"
            },
            "radio_spend": {
                "type": "float",
                "required": False,
                "example": 10000.00,
                "description": "Radio advertising spend",
                "stats_rationale": "Similar adstock properties to TV but typically shorter decay. Often correlated with TV in media plans.",
                "marketing_rationale": "Frequency builder, often used to complement TV. Geographic targeting for local markets.",
                "transformation": "adstock + saturation"
            },
            "print_spend": {
                "type": "float",
                "required": False,
                "example": 5000.00,
                "description": "Print advertising spend (newspaper, magazine)",
                "stats_rationale": "Declining medium with potential structural breaks. May have different effects by publication type.",
                "marketing_rationale": "Credibility builder for certain audiences. Long-form storytelling. Declining reach in digital age.",
                "transformation": "adstock + saturation"
            },
            "ooh_spend": {
                "type": "float",
                "required": False,
                "example": 8000.00,
                "description": "Out-of-home advertising spend (billboards, transit)",
                "stats_rationale": "Geographic variation important. Exposure-based rather than impression-based measurement.",
                "marketing_rationale": "Location-based awareness. Works well for local businesses. Brand presence in physical world.",
                "transformation": "adstock + saturation"
            },
            
            # =====================================================================
            # CONTROL VARIABLES (Confounders)
            # =====================================================================
            "price": {
                "type": "float",
                "required": True,
                "example": 29.99,
                "description": "Average selling price or price index",
                "stats_rationale": "Critical control variable. Price elasticity estimation. May be endogenous - consider instrumental variables.",
                "marketing_rationale": "Directly impacts demand. Promotions and discounts must be controlled to isolate media effects.",
                "validation": "Check for correlation with promotional media spend"
            },
            "distribution": {
                "type": "float",
                "required": False,
                "example": 85.5,
                "description": "Distribution/availability metric (% stores carrying, ACV)",
                "stats_rationale": "Controls for supply-side variation. Prevents attribution of availability gains to media.",
                "marketing_rationale": "Product availability drives sales independent of marketing. New store openings, stock-outs matter.",
                "validation": "Scale 0-100 or count of distribution points"
            },
            "competitor_spend": {
                "type": "float",
                "required": False,
                "example": 40000.00,
                "description": "Estimated competitor advertising spend",
                "stats_rationale": "Controls for competitive effects. Share of voice analysis. May show negative coefficient.",
                "marketing_rationale": "Competitor advertising can suppress or stimulate category demand. Important for relative effectiveness.",
                "validation": "Often estimated from industry reports or media monitoring"
            },
            "economic_index": {
                "type": "float",
                "required": False,
                "example": 102.5,
                "description": "Economic indicator (GDP, consumer confidence, unemployment)",
                "stats_rationale": "Macro-economic control. Prevents attribution of economic cycles to media. May use multiple indices.",
                "marketing_rationale": "Consumer spending power affects all sales. Recession vs boom periods have different baselines.",
                "validation": "Use consistent index; normalize if combining multiple indicators"
            },
            
            # =====================================================================
            # SEASONALITY & EVENTS
            # =====================================================================
            "is_holiday": {
                "type": "boolean",
                "required": False,
                "example": True,
                "description": "Holiday indicator (Christmas, Thanksgiving, etc.)",
                "stats_rationale": "Categorical dummy variable. Captures discrete level shifts. May interact with media variables.",
                "marketing_rationale": "Holidays drive significant sales spikes. Gift-giving occasions, travel periods, shopping events.",
                "validation": "Binary 0/1; consider holiday-specific dummies for major events"
            },
            "is_promotion": {
                "type": "boolean",
                "required": True,
                "example": False,
                "description": "Major promotion indicator",
                "stats_rationale": "Controls for promotional lifts. Critical to isolate base vs incremental effects. May have post-promotion dips.",
                "marketing_rationale": "Sales promotions (BOGO, discounts) drive short-term volume. Must separate from media effects.",
                "validation": "Binary 0/1; consider promotion depth as continuous variable"
            },
            "special_event": {
                "type": "string",
                "required": False,
                "example": "super_bowl",
                "description": "Special event identifier (Super Bowl, Olympics, product launch)",
                "stats_rationale": "Event dummies or time-varying intercepts. High-profile events may interact with media (halo effects).",
                "marketing_rationale": "Major events create awareness opportunities. Product launches reset baseline. Cultural moments amplify reach.",
                "validation": "Categorical; use consistent naming convention"
            },
            
            # =====================================================================
            # IMPRESSIONS / GRPs (Alternative to Spend)
            # =====================================================================
            "tv_grp": {
                "type": "float",
                "required": False,
                "example": 150.0,
                "description": "Television Gross Rating Points",
                "stats_rationale": "Alternative to spend; measures exposure. Accounts for media cost variation. Better for effectiveness vs efficiency.",
                "marketing_rationale": "GRPs measure reach × frequency. 100 GRPs = reaching 100% of target once (or 50% twice, etc.).",
                "validation": "Must match target audience definition used in planning"
            },
            "digital_impressions": {
                "type": "float",
                "required": False,
                "example": 5000000,
                "description": "Digital ad impressions served",
                "stats_rationale": "Volume metric independent of CPM variation. May need viewability adjustment. Often log-transformed.",
                "marketing_rationale": "Impressions measure opportunity to see. Quality varies by placement, viewability, attention.",
                "validation": "Consider viewable impressions for accuracy"
            }
        }
    
    def get_required_fields(self) -> List[str]:
        return [k for k, v in self.schema_definition.items() if v.get("required", False)]
    
    def get_optional_fields(self) -> List[str]:
        return [k for k, v in self.schema_definition.items() if not v.get("required", False)]
    
    def generate_sample_data(self, n_weeks: int = 104) -> pd.DataFrame:
        """Generate realistic sample MMM data for demonstration."""
        np.random.seed(42)
        
        dates = pd.date_range(start='2022-01-01', periods=n_weeks, freq='W')
        
        # Base seasonality
        week_of_year = np.array([d.isocalendar()[1] for d in dates])
        seasonality = 1 + 0.3 * np.sin(2 * np.pi * week_of_year / 52) + 0.15 * np.sin(4 * np.pi * week_of_year / 52)
        
        # Trend
        trend = 1 + 0.001 * np.arange(n_weeks)
        
        # Media spends with realistic patterns
        tv_spend = np.maximum(0, 50000 + 20000 * np.sin(2 * np.pi * week_of_year / 52) + np.random.normal(0, 10000, n_weeks))
        digital_spend = np.maximum(0, 30000 + 10000 * np.random.random(n_weeks) + 5000 * np.sin(4 * np.pi * week_of_year / 52))
        social_spend = np.maximum(0, 15000 + 5000 * np.random.random(n_weeks))
        
        # Apply adstock effect
        def adstock(x, decay=0.7):
            result = np.zeros_like(x)
            result[0] = x[0]
            for i in range(1, len(x)):
                result[i] = x[i] + decay * result[i-1]
            return result
        
        # Apply saturation (Hill function)
        def hill_saturation(x, K=50000, S=2):
            return x**S / (K**S + x**S)
        
        tv_effect = hill_saturation(adstock(tv_spend, 0.7), K=80000, S=1.5)
        digital_effect = hill_saturation(adstock(digital_spend, 0.4), K=50000, S=2)
        social_effect = hill_saturation(adstock(social_spend, 0.3), K=30000, S=2)
        
        # Control variables
        price = 29.99 + np.random.normal(0, 2, n_weeks)
        price_effect = -0.05 * (price - 29.99)
        
        # Promotions
        is_promotion = np.random.random(n_weeks) < 0.15
        promotion_effect = 0.2 * is_promotion
        
        # Holidays
        is_holiday = np.isin(week_of_year, [47, 48, 49, 50, 51, 52, 1, 2])
        holiday_effect = 0.25 * is_holiday
        
        # Combine effects to create revenue
        base_revenue = 100000
        revenue = base_revenue * seasonality * trend * (
            1 + 
            0.4 * tv_effect + 
            0.3 * digital_effect + 
            0.15 * social_effect +
            price_effect +
            promotion_effect +
            holiday_effect +
            np.random.normal(0, 0.05, n_weeks)
        )
        
        return pd.DataFrame({
            'date': dates,
            'revenue': revenue.round(2),
            'tv_spend': tv_spend.round(2),
            'digital_spend': digital_spend.round(2),
            'social_spend': social_spend.round(2),
            'price': price.round(2),
            'is_promotion': is_promotion.astype(int),
            'is_holiday': is_holiday.astype(int)
        })


# =============================================================================
# EDUCATIONAL CONTENT
# =============================================================================
class MMMEducation:
    """Core educational content for MMM concepts."""
    
    @staticmethod
    def get_module_content() -> Dict:
        return {
            "1_introduction": {
                "title": "1️⃣ What is Media Mix Modeling?",
                "learning_objectives": [
                    "Understand the business problem MMM solves",
                    "Distinguish MMM from attribution models",
                    "Recognize when to use MMM"
                ],
                "stats_content": """
                **Statistical Perspective:**
                
                Media Mix Modeling is a **regression-based econometric technique** that quantifies the relationship 
                between marketing inputs (X) and business outcomes (Y) while controlling for confounding variables (Z).
                
                The core approach is to decompose observed variation in the dependent variable into:
                - **Systematic variation** explained by marketing activities
                - **Control factors** (price, seasonality, competition)
                - **Residual noise** (unexplained variation)
                
                Key statistical assumptions:
                - Linearity (or known non-linear transformations)
                - Independence of errors
                - Homoscedasticity (constant variance)
                - No perfect multicollinearity
                """,
                "marketing_content": """
                **Marketing Perspective:**
                
                MMM answers the fundamental question every CMO asks: **"Which half of my advertising is working?"**
                
                It helps marketers understand:
                - **ROI by Channel**: How much revenue does each $1 of TV, digital, social generate?
                - **Optimal Budget Allocation**: Where should we shift budget for maximum impact?
                - **Saturation Points**: At what spending level do diminishing returns kick in?
                - **Carryover Effects**: How long do ads continue to influence sales?
                
                Unlike digital attribution (which tracks user-level clicks), MMM:
                - Works with aggregate data (no cookies needed)
                - Captures offline media (TV, radio, OOH)
                - Accounts for external factors (economy, weather)
                - Provides causal estimates (not just correlation)
                """
            },
            "2_data_requirements": {
                "title": "2️⃣ Data Requirements & Schema",
                "learning_objectives": [
                    "Identify required vs optional data elements",
                    "Understand data granularity tradeoffs",
                    "Prepare data for modeling"
                ],
                "stats_content": """
                **Statistical Data Considerations:**
                
                **Granularity**: Weekly data is the standard, balancing:
                - Sufficient observations (104 weeks = 2 years minimum)
                - Reduced noise vs daily data
                - Appropriate lag structure for media effects
                
                **Variance Requirements**:
                - Each predictor needs sufficient variation for estimation
                - Highly correlated predictors cause multicollinearity
                - Variance Inflation Factor (VIF) < 5 is recommended
                
                **Stationarity**: Time series should be trend-stationary after transformations.
                Consider differencing or de-trending if unit roots present.
                """,
                "marketing_content": """
                **Marketing Data Considerations:**
                
                **Media Data Best Practices**:
                - Capture all paid media (TV, digital, social, print, radio, OOH)
                - Include both spend AND impressions/GRPs when available
                - Separate by campaign type (brand vs performance)
                - Track media at the same geographic level as sales
                
                **Control Variables Matter**:
                - Price and promotions are CRITICAL - they drive huge sales variation
                - Distribution changes (new stores, stock-outs) must be captured
                - Competitive activity affects your results
                
                **Common Data Pitfalls**:
                - Missing holiday/event flags
                - Aggregating too many channels (lose granularity)
                - Not capturing organic search (can conflate with paid)
                """
            },
            "3_adstock": {
                "title": "3️⃣ Adstock: Carryover Effects",
                "learning_objectives": [
                    "Understand why advertising effects persist over time",
                    "Learn the geometric decay adstock formula",
                    "Interpret decay rate parameters"
                ],
                "stats_content": """
                **Statistical Formulation:**
                
                Adstock transforms instantaneous spend into a distributed lag effect:
                
                ```
                Adstock(t) = Spend(t) + λ × Adstock(t-1)
                ```
                
                Where λ (lambda) is the **decay rate** (0 < λ < 1).
                
                This is equivalent to an infinite geometric series:
                ```
                Adstock(t) = Spend(t) + λ×Spend(t-1) + λ²×Spend(t-2) + ...
                ```
                
                **Half-life** = log(0.5) / log(λ)
                
                For λ = 0.7: Half-life ≈ 2 weeks
                For λ = 0.9: Half-life ≈ 6.6 weeks
                
                In PyMC, we estimate λ as a parameter with a Beta prior.
                """,
                "marketing_content": """
                **Marketing Interpretation:**
                
                **Why Ads Have Carryover**:
                - Brand awareness doesn't disappear immediately
                - Customers see an ad today, buy next week
                - Repeated exposure builds memory structures
                - Word-of-mouth spreads the message
                
                **Decay Rate by Channel** (typical ranges):
                - **TV**: 0.6-0.8 (effects last 2-8 weeks)
                - **Digital Display**: 0.3-0.5 (effects last 1-2 weeks)
                - **Paid Search**: 0.1-0.3 (very immediate effects)
                - **Radio**: 0.5-0.7 (similar to TV, slightly faster)
                - **Social**: 0.3-0.5 (viral can extend this)
                
                **Business Implications**:
                - High decay = good for short-term promotions
                - Low decay = good for brand building
                - Understanding carryover helps with flighting strategies
                """
            },
            "4_saturation": {
                "title": "4️⃣ Saturation: Diminishing Returns",
                "learning_objectives": [
                    "Understand the economic principle of diminishing returns",
                    "Learn the Hill function for saturation modeling",
                    "Identify saturation points for budget optimization"
                ],
                "stats_content": """
                **Statistical Formulation:**
                
                The **Hill function** (also called Hill equation or sigmoid) models saturation:
                
                ```
                Saturated(x) = x^S / (K^S + x^S)
                ```
                
                Parameters:
                - **K** (half-saturation): Spend level at 50% of maximum effect
                - **S** (shape): Controls curve steepness (S=1 is hyperbolic, S>1 is S-shaped)
                
                Alternative: **Log transformation** (simpler but less flexible)
                ```
                Saturated(x) = log(1 + x)
                ```
                
                In PyMC, K and S are estimated with priors informed by domain knowledge.
                """,
                "marketing_content": """
                **Marketing Interpretation:**
                
                **Why Saturation Matters**:
                - First $10K in TV reaches new audiences
                - Next $10K reaches fewer new people (overlap)
                - Eventually, everyone's seen the ad multiple times
                - Spending more doesn't help—you're "saturated"
                
                **Saturation by Channel** (relative):
                - **TV**: Saturates at high spend (broad reach)
                - **Digital**: Saturates faster (finite audiences in platforms)
                - **Niche Media**: Saturates very quickly (small audiences)
                
                **Optimization Implications**:
                - Optimal spend is where marginal ROI = 1.0
                - Over-investing in saturated channels wastes budget
                - Diversification exploits varying saturation curves
                
                **Example**: If TV saturates at $100K/week, spending $150K is inefficient.
                Better to redirect $50K to under-saturated digital.
                """
            },
            "5_bayesian_model": {
                "title": "5️⃣ Bayesian Framework with PyMC",
                "learning_objectives": [
                    "Understand Bayesian vs frequentist approaches",
                    "Learn the PyMC model structure for MMM",
                    "Interpret posterior distributions"
                ],
                "stats_content": """
                **Why Bayesian for MMM?**
                
                1. **Regularization**: Priors prevent overfitting with limited data
                2. **Uncertainty Quantification**: Full posterior distributions, not just point estimates
                3. **Prior Knowledge**: Encode domain expertise (e.g., "TV effect is positive")
                4. **Hierarchical Models**: Share information across brands, regions
                
                **Core Equation**:
                ```
                Y ~ Normal(μ, σ)
                μ = α + Σ βᵢ × Saturate(Adstock(Xᵢ)) + Σ γⱼ × Zⱼ
                ```
                
                **Prior Distributions** (example):
                ```python
                α ~ Normal(mean_revenue, std_revenue)      # Intercept
                β ~ HalfNormal(1)                          # Media coefficients (positive)
                λ ~ Beta(3, 3)                             # Decay rates (0.3-0.7 typical)
                K ~ HalfNormal(median_spend)               # Half-saturation
                σ ~ HalfNormal(1)                          # Noise
                ```
                """,
                "marketing_content": """
                **Marketing Benefits of Bayesian**:
                
                **1. Incorporate Prior Knowledge**
                - "We know TV works—set positive prior"
                - "Digital rarely has >5x ROI—constrain upper bound"
                - Historical studies inform current estimates
                
                **2. Uncertainty for Decision Making**
                - "There's 80% probability TV ROI is between 1.2-1.8"
                - Not just "TV ROI is 1.5"
                - Enables risk-aware budget allocation
                
                **3. Better with Small Data**
                - MMM often has only 104-156 data points
                - Priors stabilize estimates
                - Regularization prevents wild coefficients
                
                **4. Model Validation**
                - Prior predictive checks: "Does the model make sense before seeing data?"
                - Posterior predictive checks: "Does the model reproduce the data patterns?"
                """
            },
            "6_interpretation": {
                "title": "6️⃣ Interpreting Results & ROI",
                "learning_objectives": [
                    "Calculate contribution and ROI from model outputs",
                    "Understand confidence intervals for business decisions",
                    "Translate statistics into actionable insights"
                ],
                "stats_content": """
                **From Coefficients to Business Metrics:**
                
                **1. Channel Contribution**:
                ```
                Contribution_i = β_i × Saturate(Adstock(X_i))
                % Contribution = Contribution_i / Σ(all contributions)
                ```
                
                **2. Return on Investment (ROI)**:
                ```
                ROI_i = Σ(Contribution_i) / Σ(Spend_i)
                ```
                
                **3. Marginal ROI (mROI)** - more useful for optimization:
                ```
                mROI = ∂Revenue / ∂Spend = β × ∂Saturate/∂Adstock
                ```
                
                At high spend, mROI → 0 due to saturation.
                
                **Credible Intervals**:
                - Use 80% or 90% credible intervals for decisions
                - If interval includes 1.0, investment is uncertain to be profitable
                """,
                "marketing_content": """
                **Translating to Marketing Decisions:**
                
                **Key Outputs**:
                
                | Metric | What It Tells You |
                |--------|-------------------|
                | **Contribution** | How much revenue each channel drove |
                | **Average ROI** | Overall return for every $1 spent |
                | **Marginal ROI** | Return on the NEXT $1 (for optimization) |
                | **Saturation %** | How close to diminishing returns |
                
                **Decision Framework**:
                
                1. **Channels with mROI > 1.5**: Increase investment
                2. **Channels with mROI 1.0-1.5**: Maintain (monitor for saturation)
                3. **Channels with mROI < 1.0**: Reduce or cut
                
                **Reality Check Questions**:
                - Does TV contribution align with brand tracking lifts?
                - Do digital results match platform-reported conversions (directionally)?
                - Are seasonal patterns captured correctly?
                """
            },
            "7_optimization": {
                "title": "7️⃣ Budget Optimization",
                "learning_objectives": [
                    "Use MMM outputs for budget allocation",
                    "Understand scenario planning with uncertainty",
                    "Apply constraints for realistic optimization"
                ],
                "stats_content": """
                **Optimization Problem Formulation:**
                
                **Objective**: Maximize expected revenue
                ```
                max Σ f_i(x_i)  where f_i is the response curve for channel i
                ```
                
                **Subject to**:
                ```
                Σ x_i ≤ B  (total budget constraint)
                x_i ≥ L_i  (minimum spend constraints)
                x_i ≤ U_i  (maximum spend constraints)
                ```
                
                **Solution Approach**:
                - Analytical (Lagrangian) for simple cases
                - Numerical optimization (scipy.optimize)
                - Simulation-based for uncertainty propagation
                
                **Scenario Analysis**:
                - Sample from posterior to propagate uncertainty
                - Report distribution of optimal allocations
                - Robust optimization: optimize for worst-case scenarios
                """,
                "marketing_content": """
                **Practical Budget Allocation:**
                
                **The Optimization Process**:
                1. Set total budget constraint
                2. Define channel min/max (operational limits)
                3. Run optimization across posterior samples
                4. Get recommended allocation with confidence ranges
                
                **Real-World Constraints**:
                - **Minimum Viable Spend**: Need $50K/week in TV for impact
                - **Maximum Capacity**: Can only produce so many ads
                - **Contracts**: Pre-committed media buys
                - **Testing Budget**: Reserve 10-15% for experiments
                
                **Scenario Planning**:
                - "What if we cut TV by 20%?"
                - "What if digital CPMs increase 30%?"
                - "What's the optimal mix for Q4 holiday?"
                
                **Implementation Tips**:
                - Don't shift more than 20-30% in one period
                - Monitor in-market for validation
                - Re-run model quarterly with new data
                """
            }
        }


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def plot_adstock_transformation(spend: np.ndarray, decay_rates: List[float]) -> go.Figure:
    """Visualize adstock transformation with different decay rates."""
    fig = go.Figure()
    
    for decay in decay_rates:
        adstock = np.zeros_like(spend, dtype=float)
        adstock[0] = spend[0]
        for i in range(1, len(spend)):
            adstock[i] = spend[i] + decay * adstock[i-1]
        
        half_life = np.log(0.5) / np.log(decay) if decay > 0 else 0
        fig.add_trace(go.Scatter(
            x=np.arange(len(spend)),
            y=adstock,
            mode='lines',
            name=f'λ={decay} (half-life={half_life:.1f} weeks)',
            line=dict(width=2)
        ))
    
    # Add original spend
    fig.add_trace(go.Scatter(
        x=np.arange(len(spend)),
        y=spend,
        mode='lines',
        name='Original Spend',
        line=dict(width=2, dash='dot', color='gray')
    ))
    
    fig.update_layout(
        title='Adstock Transformation: Carryover Effects',
        xaxis_title='Week',
        yaxis_title='Effective Spend (after adstock)',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400
    )
    return fig


def plot_saturation_curve(max_spend: float, K_values: List[float], S: float = 2) -> go.Figure:
    """Visualize saturation curve (Hill function) with different half-saturation points."""
    x = np.linspace(0, max_spend, 200)
    
    fig = go.Figure()
    
    for K in K_values:
        y = x**S / (K**S + x**S)
        fig.add_trace(go.Scatter(
            x=x,
            y=y,
            mode='lines',
            name=f'K={K/1000:.0f}K (50% saturation at ${K/1000:.0f}K)',
            line=dict(width=2)
        ))
        # Add 50% marker
        fig.add_trace(go.Scatter(
            x=[K],
            y=[0.5],
            mode='markers',
            marker=dict(size=10, symbol='x'),
            showlegend=False
        ))
    
    fig.update_layout(
        title=f'Saturation Curve (Hill Function, S={S})',
        xaxis_title='Weekly Spend ($)',
        yaxis_title='Saturated Effect (0-1)',
        yaxis=dict(range=[0, 1.1]),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400
    )
    return fig


def plot_response_curve(spend_range: np.ndarray, decay: float, K: float, S: float, beta: float) -> go.Figure:
    """Plot the full response curve combining adstock and saturation."""
    # Apply adstock (simplified steady-state for visualization)
    effective_spend = spend_range / (1 - decay)
    
    # Apply saturation
    saturated = effective_spend**S / (K**S + effective_spend**S)
    
    # Apply coefficient
    response = beta * saturated
    
    # Calculate ROI curve
    roi = np.where(spend_range > 0, response / spend_range * spend_range.max(), 0)
    
    # Calculate marginal ROI (derivative)
    marginal_roi = np.gradient(response, spend_range)
    
    fig = make_subplots(rows=1, cols=2, 
                        subplot_titles=('Response Curve', 'ROI Curves'))
    
    # Response curve
    fig.add_trace(go.Scatter(
        x=spend_range, y=response, mode='lines', 
        name='Revenue Response', line=dict(color='blue', width=3)
    ), row=1, col=1)
    
    # ROI curves
    fig.add_trace(go.Scatter(
        x=spend_range, y=marginal_roi * 100, mode='lines',
        name='Marginal ROI', line=dict(color='red', width=2)
    ), row=1, col=2)
    
    # Add break-even line
    fig.add_hline(y=1, line_dash="dash", line_color="green", 
                  annotation_text="Break-even (ROI=1)", row=1, col=2)
    
    fig.update_xaxes(title_text="Weekly Spend ($)", row=1, col=1)
    fig.update_xaxes(title_text="Weekly Spend ($)", row=1, col=2)
    fig.update_yaxes(title_text="Revenue Contribution ($)", row=1, col=1)
    fig.update_yaxes(title_text="ROI", row=1, col=2)
    
    fig.update_layout(height=400, showlegend=True)
    return fig


def plot_decomposition(df: pd.DataFrame, contributions: Dict[str, np.ndarray]) -> go.Figure:
    """Create a stacked area chart showing revenue decomposition."""
    fig = go.Figure()
    
    colors = {
        'base': '#636EFA',
        'tv': '#EF553B', 
        'digital': '#00CC96',
        'social': '#AB63FA',
        'promotion': '#FFA15A',
        'holiday': '#19D3F3',
        'other': '#FF6692'
    }
    
    for name, values in contributions.items():
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=values,
            mode='lines',
            stackgroup='one',
            name=name.replace('_', ' ').title(),
            line=dict(width=0.5),
            fillcolor=colors.get(name, '#B6E880')
        ))
    
    # Add actual revenue line
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['revenue'],
        mode='lines',
        name='Actual Revenue',
        line=dict(color='black', width=2, dash='dot')
    ))
    
    fig.update_layout(
        title='Revenue Decomposition by Driver',
        xaxis_title='Date',
        yaxis_title='Revenue ($)',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=1.02),
        height=500
    )
    return fig


# =============================================================================
# PYMC MODEL CODE GENERATOR
# =============================================================================
def generate_pymc_code(media_channels: List[str], control_vars: List[str]) -> str:
    """Generate PyMC model code based on selected variables."""
    
    code = '''"""
PyMC Media Mix Model
====================
Auto-generated code for your MMM specification.
"""

import pymc as pm
import numpy as np
import pandas as pd
import arviz as az
from typing import Tuple

def adstock_transform(x: np.ndarray, decay: float) -> np.ndarray:
    """Apply geometric adstock transformation."""
    result = np.zeros_like(x, dtype=float)
    result[0] = x[0]
    for i in range(1, len(x)):
        result[i] = x[i] + decay * result[i-1]
    return result

def hill_saturation(x: np.ndarray, K: float, S: float) -> np.ndarray:
    """Apply Hill function saturation."""
    return x**S / (K**S + x**S)

def build_mmm_model(df: pd.DataFrame) -> pm.Model:
    """
    Build a Bayesian MMM using PyMC.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with columns: date, revenue, {media_channels}, {control_vars}
    
    Returns
    -------
    pm.Model : Compiled PyMC model
    """
    
    # Scale data for numerical stability
    revenue_mean = df['revenue'].mean()
    revenue_std = df['revenue'].std()
    y = (df['revenue'].values - revenue_mean) / revenue_std
    
'''
    
    # Add media channel preprocessing
    for channel in media_channels:
        code += f'''    # {channel} preprocessing
    {channel}_raw = df['{channel}'].values
    {channel}_mean = {channel}_raw.mean()
    {channel}_scaled = {channel}_raw / {channel}_mean if {channel}_mean > 0 else {channel}_raw
    
'''
    
    # Add control variable preprocessing
    for control in control_vars:
        code += f'''    # {control} preprocessing
    {control}_data = df['{control}'].values
    {control}_scaled = ({control}_data - {control}_data.mean()) / {control}_data.std()
    
'''
    
    code += '''    
    with pm.Model() as mmm:
        # =====================================================================
        # PRIORS
        # =====================================================================
        
        # Intercept (baseline sales)
        intercept = pm.Normal('intercept', mu=0, sigma=1)
        
        # Noise
        sigma = pm.HalfNormal('sigma', sigma=0.5)
        
'''
    
    # Add media channel parameters
    for channel in media_channels:
        code += f'''        # --- {channel.upper()} Parameters ---
        # Decay rate (adstock)
        {channel}_decay = pm.Beta('{channel}_decay', alpha=3, beta=3)  # Prior centered ~0.5
        
        # Half-saturation point
        {channel}_K = pm.HalfNormal('{channel}_K', sigma=1)  # Scaled units
        
        # Shape parameter (often fixed at 2 for identifiability)
        {channel}_S = 2.0  # Fixed
        
        # Effect coefficient (positive effects only)
        {channel}_beta = pm.HalfNormal('{channel}_beta', sigma=0.5)
        
'''
    
    # Add control variable parameters
    for control in control_vars:
        code += f'''        # {control} effect
        {control}_beta = pm.Normal('{control}_beta', mu=0, sigma=0.5)
        
'''
    
    code += '''        # =====================================================================
        # TRANSFORMATIONS (Deterministic)
        # =====================================================================
        
'''
    
    for channel in media_channels:
        code += f'''        # {channel}: adstock -> saturation
        {channel}_adstocked = pm.Deterministic(
            '{channel}_adstocked',
            # Note: In practice, use pytensor scan for adstock
            # This is simplified for illustration
            {channel}_scaled  # Placeholder - implement proper adstock
        )
        {channel}_saturated = pm.Deterministic(
            '{channel}_saturated', 
            {channel}_adstocked**{channel}_S / ({channel}_K**{channel}_S + {channel}_adstocked**{channel}_S)
        )
        
'''
    
    code += '''        # =====================================================================
        # LIKELIHOOD
        # =====================================================================
        
        # Expected value (linear combination)
        mu = intercept
'''
    
    for channel in media_channels:
        code += f'''        mu = mu + {channel}_beta * {channel}_saturated
'''
    
    for control in control_vars:
        code += f'''        mu = mu + {control}_beta * {control}_scaled
'''
    
    code += '''
        # Likelihood
        likelihood = pm.Normal('revenue', mu=mu, sigma=sigma, observed=y)
        
    return mmm


def fit_model(model: pm.Model, draws: int = 1000, tune: int = 1000) -> az.InferenceData:
    """
    Fit the MMM using MCMC sampling.
    
    Parameters
    ----------
    model : pm.Model
        Compiled PyMC model
    draws : int
        Number of posterior samples per chain
    tune : int
        Number of tuning samples (discarded)
    
    Returns
    -------
    az.InferenceData : Posterior samples and diagnostics
    """
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=4,
            cores=4,
            target_accept=0.9,  # Higher for complex posteriors
            return_inferencedata=True
        )
    return trace


def calculate_contributions(trace: az.InferenceData, df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate channel contributions from posterior samples.
    
    Returns DataFrame with mean contributions and credible intervals.
    """
    # Extract posterior means
    posterior = trace.posterior
    
    contributions = {}
'''
    
    for channel in media_channels:
        code += f'''    
    # {channel} contribution
    {channel}_beta_mean = float(posterior['{channel}_beta'].mean())
    {channel}_saturated_mean = float(posterior['{channel}_saturated'].mean(dim=['chain', 'draw']))
    contributions['{channel}'] = {channel}_beta_mean * {channel}_saturated_mean
'''
    
    code += '''
    
    return pd.DataFrame(contributions)


def calculate_roi(contributions: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Calculate ROI for each channel."""
    roi_data = []
    
    for channel in contributions.columns:
        if channel in df.columns:
            total_contribution = contributions[channel].sum()
            total_spend = df[channel].sum()
            roi = total_contribution / total_spend if total_spend > 0 else 0
            roi_data.append({
                'channel': channel,
                'total_contribution': total_contribution,
                'total_spend': total_spend,
                'roi': roi
            })
    
    return pd.DataFrame(roi_data)


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
if __name__ == "__main__":
    # Load your data
    df = pd.read_csv('your_data.csv', parse_dates=['date'])
    
    # Build model
    model = build_mmm_model(df)
    
    # Prior predictive check (recommended)
    with model:
        prior_pred = pm.sample_prior_predictive(samples=500)
    
    # Fit model
    trace = fit_model(model, draws=2000, tune=2000)
    
    # Diagnostics
    print(az.summary(trace, var_names=['~adstocked', '~saturated']))
    
    # Calculate results
    contributions = calculate_contributions(trace, df)
    roi = calculate_roi(contributions, df)
    print(roi)
'''
    
    return code


# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    # Sidebar navigation
    st.sidebar.markdown('<p class="main-header">🎓 Learn the Mechanics of Media Mix Modeling</p>', unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    modules = [
        "🏠 Home",
        "📋 Data Schema",
        "1️⃣ Introduction to MMM",
        "2️⃣ Data Requirements",
        "3️⃣ Adstock (Carryover)",
        "4️⃣ Saturation (Diminishing Returns)",
        "5️⃣ Bayesian Model (PyMC)",
        "6️⃣ Interpretation & ROI",
        "7️⃣ Budget Optimization",
        "🔧 Code Generator"
    ]
    
    selected_module = st.sidebar.radio("Navigate", modules)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Learning Progress")
    progress = st.sidebar.progress(0)
    
    # Initialize schema
    schema = MMMDataSchema()
    education = MMMEducation()
    content = education.get_module_content()
    
    # ==========================================================================
    # HOME PAGE
    # ==========================================================================
    if selected_module == "🏠 Home":
        st.markdown('<p class="main-header">📊 Media Mix Modeling Educational Lab</p>', unsafe_allow_html=True)
        
        st.markdown("""
        Welcome to the **MMM Educational Lab**—an interactive learning environment that teaches you 
        the mechanics of Media Mix Modeling using PyMC, explained in **both statistical and marketing terms**.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="stats-box">
            <h3>📐 For Data Scientists</h3>
            <p>Learn the statistical foundations: Bayesian regression, adstock transformations, 
            Hill functions, MCMC sampling, and posterior inference.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="marketing-box">
            <h3>📈 For Marketers</h3>
            <p>Understand what MMM tells you: ROI by channel, optimal budget allocation, 
            carryover effects, and saturation points.</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("### 📚 Learning Modules")
        
        for i, (key, val) in enumerate(content.items()):
            with st.expander(val['title']):
                st.markdown("**Learning Objectives:**")
                for obj in val['learning_objectives']:
                    st.markdown(f"- {obj}")
        
        st.markdown("---")
        st.markdown("### 🚀 Quick Start")
        st.info("""
        1. **Start with Data Schema** to understand required inputs
        2. **Work through modules 1-7** sequentially
        3. **Use the Code Generator** to create your own PyMC model
        4. **Upload your data** to see concepts applied to real numbers
        """)
    
    # ==========================================================================
    # DATA SCHEMA PAGE
    # ==========================================================================
    elif selected_module == "📋 Data Schema":
        st.markdown('<p class="main-header">📋 MMM Data Schema</p>', unsafe_allow_html=True)
        
        st.markdown("""
        This schema defines all the data elements for Media Mix Modeling. Each field includes:
        - **Statistical rationale**: Why it matters for the model
        - **Marketing rationale**: Why it matters for business decisions
        """)
        
        # Data upload section
        st.markdown('<p class="section-header">📤 Upload Your Data</p>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Upload CSV file matching the schema below",
            type=['csv'],
            help="Weekly data with date, revenue, media spend, and control variables"
        )
        
        if uploaded_file is not None:
            df_uploaded = pd.read_csv(uploaded_file, parse_dates=['date'])
            st.session_state['user_data'] = df_uploaded
            st.success(f"✅ Loaded {len(df_uploaded)} rows")
            st.dataframe(df_uploaded.head())
        else:
            st.info("💡 No data uploaded. Using sample data for demonstrations.")
            if 'sample_data' not in st.session_state:
                st.session_state['sample_data'] = schema.generate_sample_data()
        
        # Schema documentation
        st.markdown('<p class="section-header">📖 Schema Documentation</p>', unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["📊 Required Fields", "📋 Optional Fields"])
        
        with tab1:
            required = schema.get_required_fields()
            for field in required:
                details = schema.schema_definition[field]
                with st.expander(f"**{field}** ({details['type']}) ✅ Required"):
                    st.markdown(f"**Description**: {details['description']}")
                    st.markdown(f"**Example**: `{details['example']}`")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("""
                        <div class="stats-box">
                        <strong>📐 Statistical Rationale</strong>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(details['stats_rationale'])
                    
                    with col2:
                        st.markdown("""
                        <div class="marketing-box">
                        <strong>📈 Marketing Rationale</strong>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(details['marketing_rationale'])
        
        with tab2:
            optional = schema.get_optional_fields()
            for field in optional:
                details = schema.schema_definition[field]
                with st.expander(f"**{field}** ({details['type']})"):
                    st.markdown(f"**Description**: {details['description']}")
                    st.markdown(f"**Example**: `{details['example']}`")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("""
                        <div class="stats-box">
                        <strong>📐 Statistical Rationale</strong>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(details['stats_rationale'])
                    
                    with col2:
                        st.markdown("""
                        <div class="marketing-box">
                        <strong>📈 Marketing Rationale</strong>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(details['marketing_rationale'])
        
        # Download sample schema
        st.markdown('<p class="section-header">📥 Download Template</p>', unsafe_allow_html=True)
        
        sample_df = schema.generate_sample_data()
        csv = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Sample Data (CSV)",
            data=csv,
            file_name="mmm_sample_data.csv",
            mime="text/csv"
        )
        
        st.dataframe(sample_df.head(10))
    
    # ==========================================================================
    # MODULE PAGES (1-7)
    # ==========================================================================
    elif selected_module.startswith("1️⃣"):
        module = content["1_introduction"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        with tab1:
            st.markdown(module['stats_content'])
            
            st.markdown("### The Core Equation")
            st.latex(r"Y = \alpha + \sum_{i=1}^{n} \beta_i \cdot f(X_i) + \sum_{j=1}^{m} \gamma_j \cdot Z_j + \epsilon")
            
            st.markdown("""
            Where:
            - $Y$ = Revenue (dependent variable)
            - $\\alpha$ = Baseline (intercept)
            - $\\beta_i$ = Media effect coefficients
            - $f(X_i)$ = Transformed media variables (adstock + saturation)
            - $\\gamma_j$ = Control variable coefficients
            - $Z_j$ = Control variables (price, seasonality, etc.)
            - $\\epsilon$ = Error term
            """)
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### MMM vs Attribution: Key Differences")
            
            comparison_data = {
                'Aspect': ['Data Level', 'Media Coverage', 'External Factors', 'Methodology', 'Time Horizon'],
                'MMM': ['Aggregate (weekly)', 'All media (incl. offline)', 'Included (price, economy)', 'Econometric regression', 'Strategic (quarterly)'],
                'Attribution': ['User-level', 'Digital only', 'Not included', 'Rule/algorithm-based', 'Tactical (daily)']
            }
            st.table(pd.DataFrame(comparison_data))
        
        progress.progress(14)
    
    elif selected_module.startswith("2️⃣"):
        module = content["2_data_requirements"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        with tab1:
            st.markdown(module['stats_content'])
            
            # Sample data quality check
            df = st.session_state.get('user_data', st.session_state.get('sample_data', schema.generate_sample_data()))
            
            st.markdown("### Data Quality Diagnostics")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Observations", len(df))
            with col2:
                st.metric("Date Range", f"{(df['date'].max() - df['date'].min()).days // 7} weeks")
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            
            # Correlation matrix
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            corr_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(
                corr_matrix,
                text_auto='.2f',
                color_continuous_scale='RdBu_r',
                title='Correlation Matrix (Check for Multicollinearity)'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### Data Checklist for Marketers")
            
            checklist = {
                "✅ All paid media channels included": "TV, Digital, Social, Radio, Print, OOH",
                "✅ Price/promotion data available": "Critical for isolating media effects",
                "✅ 2+ years of weekly data": "Need sufficient history for seasonality",
                "✅ Holiday/event flags created": "Christmas, Black Friday, product launches",
                "✅ Competitive data if available": "Share of voice analysis",
            }
            
            for item, desc in checklist.items():
                st.markdown(f"**{item}**: {desc}")
        
        progress.progress(28)
    
    elif selected_module.startswith("3️⃣"):
        module = content["3_adstock"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        with tab1:
            st.markdown(module['stats_content'])
            
            st.markdown("### Interactive Adstock Visualization")
            
            col1, col2 = st.columns([1, 3])
            
            with col1:
                decay1 = st.slider("Decay λ₁", 0.1, 0.95, 0.3, 0.05)
                decay2 = st.slider("Decay λ₂", 0.1, 0.95, 0.6, 0.05)
                decay3 = st.slider("Decay λ₃", 0.1, 0.95, 0.85, 0.05)
            
            # Create sample spend pattern
            np.random.seed(42)
            spend = np.zeros(52)
            spend[5:8] = [50000, 60000, 40000]  # Campaign 1
            spend[20:25] = [30000, 40000, 50000, 40000, 20000]  # Campaign 2
            spend[40:45] = [70000, 80000, 60000, 40000, 20000]  # Campaign 3
            
            with col2:
                fig = plot_adstock_transformation(spend, [decay1, decay2, decay3])
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Half-Life Calculator")
            calc_decay = st.number_input("Enter decay rate (λ)", 0.1, 0.99, 0.7, 0.01)
            half_life = np.log(0.5) / np.log(calc_decay)
            st.info(f"**Half-life**: {half_life:.2f} weeks — This means 50% of the ad effect remains after {half_life:.1f} weeks")
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### Channel Decay Rate Guide")
            
            decay_guide = pd.DataFrame({
                'Channel': ['TV (Brand)', 'TV (DR)', 'Display', 'Paid Search', 'Social', 'Radio', 'OOH'],
                'Typical Decay': ['0.7-0.85', '0.5-0.7', '0.3-0.5', '0.1-0.3', '0.3-0.5', '0.5-0.7', '0.6-0.8'],
                'Half-Life (weeks)': ['2-4', '1-2', '0.5-1', '0.3-0.5', '0.5-1', '1-2', '1.5-3'],
                'Implication': [
                    'Long-term brand building', 
                    'Faster action, shorter memory', 
                    'Reminder function, quick decay',
                    'Immediate intent, minimal carryover',
                    'Engagement-based, viral can extend',
                    'Frequency builder, moderate carryover',
                    'Awareness builder, environmental exposure'
                ]
            })
            st.table(decay_guide)
        
        progress.progress(42)
    
    elif selected_module.startswith("4️⃣"):
        module = content["4_saturation"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        with tab1:
            st.markdown(module['stats_content'])
            
            st.markdown("### Interactive Saturation Curve")
            
            col1, col2 = st.columns([1, 3])
            
            with col1:
                max_spend = st.number_input("Max Spend ($)", 50000, 500000, 200000, 10000)
                K1 = st.slider("K₁ (half-saturation)", 10000, 200000, 50000, 5000)
                K2 = st.slider("K₂ (half-saturation)", 10000, 200000, 100000, 5000)
                S = st.slider("S (shape)", 1.0, 4.0, 2.0, 0.5)
            
            with col2:
                fig = plot_saturation_curve(max_spend, [K1, K2], S)
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Hill Function Formula")
            st.latex(r"Saturated(x) = \frac{x^S}{K^S + x^S}")
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### Saturation Zone Analysis")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("""
                **🟢 Low Saturation (0-40%)**
                
                - High marginal returns
                - Room to invest more
                - Efficient spend zone
                """)
            
            with col2:
                st.markdown("""
                **🟡 Medium Saturation (40-70%)**
                
                - Diminishing returns starting
                - Monitor efficiency
                - Consider reallocation
                """)
            
            with col3:
                st.markdown("""
                **🔴 High Saturation (70%+)**
                
                - Low marginal returns
                - Overspending likely
                - Reallocate to other channels
                """)
        
        progress.progress(56)
    
    elif selected_module.startswith("5️⃣"):
        module = content["5_bayesian_model"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        with tab1:
            st.markdown(module['stats_content'])
            
            st.markdown("### Bayes' Theorem in MMM Context")
            st.latex(r"P(\theta | Data) = \frac{P(Data | \theta) \cdot P(\theta)}{P(Data)}")
            
            st.markdown("""
            - **P(θ)**: Prior beliefs about parameters (decay, saturation, coefficients)
            - **P(Data|θ)**: Likelihood of seeing our revenue data given parameters
            - **P(θ|Data)**: Posterior — updated beliefs after seeing data
            """)
            
            st.markdown("### Simplified PyMC Model Structure")
            
            st.code("""
import pymc as pm

with pm.Model() as mmm:
    # Priors
    intercept = pm.Normal('intercept', mu=0, sigma=1)
    tv_decay = pm.Beta('tv_decay', alpha=3, beta=3)
    tv_K = pm.HalfNormal('tv_K', sigma=1)
    tv_beta = pm.HalfNormal('tv_beta', sigma=0.5)
    sigma = pm.HalfNormal('sigma', sigma=0.5)
    
    # Transformations
    tv_adstocked = adstock(tv_spend, tv_decay)
    tv_saturated = hill(tv_adstocked, tv_K, S=2)
    
    # Linear model
    mu = intercept + tv_beta * tv_saturated
    
    # Likelihood
    revenue = pm.Normal('revenue', mu=mu, sigma=sigma, observed=y)
    
    # Sample
    trace = pm.sample(2000, tune=2000, cores=4)
            """, language='python')
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### Prior Selection Guide for Marketers")
            
            prior_guide = pd.DataFrame({
                'Parameter': ['Media Effect (β)', 'Decay Rate (λ)', 'Half-Saturation (K)', 'Noise (σ)'],
                'Prior Type': ['HalfNormal(0.5)', 'Beta(3, 3)', 'HalfNormal(median_spend)', 'HalfNormal(0.5)'],
                'Reasoning': [
                    'Positive effects only; most media has modest ROI',
                    'Centered around 0.5; allows data to push higher/lower',
                    'Scale to typical spend levels in your data',
                    'Revenue variation after accounting for drivers'
                ]
            })
            st.table(prior_guide)
        
        progress.progress(70)
    
    elif selected_module.startswith("6️⃣"):
        module = content["6_interpretation"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        # Generate sample decomposition for visualization
        df = st.session_state.get('user_data', st.session_state.get('sample_data', schema.generate_sample_data()))
        
        # Simulate contributions
        np.random.seed(42)
        base = df['revenue'].mean() * 0.5 * np.ones(len(df))
        tv_contrib = df['tv_spend'] * 0.8 / df['tv_spend'].mean() * df['revenue'].mean() * 0.2
        digital_contrib = df['digital_spend'] * 0.6 / df['digital_spend'].mean() * df['revenue'].mean() * 0.15
        social_contrib = df['social_spend'] * 0.4 / df['social_spend'].mean() * df['revenue'].mean() * 0.08
        promotion_contrib = df['is_promotion'] * df['revenue'].mean() * 0.12
        other = df['revenue'] - base - tv_contrib - digital_contrib - social_contrib - promotion_contrib
        
        contributions = {
            'base': base,
            'tv': tv_contrib,
            'digital': digital_contrib,
            'social': social_contrib,
            'promotion': promotion_contrib
        }
        
        with tab1:
            st.markdown(module['stats_content'])
            
            st.markdown("### Revenue Decomposition")
            fig = plot_decomposition(df, contributions)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### Response Curve Analysis")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                selected_channel = st.selectbox("Select Channel", ['TV', 'Digital', 'Social'])
                decay = st.slider("Decay Rate", 0.1, 0.9, 0.6, 0.1)
                K = st.slider("Half-Saturation ($K)", 20000, 150000, 60000, 10000)
                beta = st.slider("Coefficient (β)", 0.1, 2.0, 0.5, 0.1)
            
            with col2:
                spend_range = np.linspace(0, 150000, 100)
                fig = plot_response_curve(spend_range, decay, K, 2.0, beta * 100000)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### Sample ROI Summary")
            
            roi_data = pd.DataFrame({
                'Channel': ['TV', 'Digital', 'Social'],
                'Total Spend': ['$2.6M', '$1.56M', '$780K'],
                'Contribution': ['$5.2M', '$2.34M', '$624K'],
                'Average ROI': ['2.0x', '1.5x', '0.8x'],
                'Marginal ROI': ['1.2x', '1.8x', '1.1x'],
                'Recommendation': ['Maintain', 'Increase', 'Test reduction']
            })
            st.table(roi_data)
            
            st.markdown("### Contribution Pie Chart")
            
            contrib_summary = pd.DataFrame({
                'Driver': ['Base/Trend', 'TV', 'Digital', 'Social', 'Promotions', 'Seasonality'],
                'Contribution': [50, 20, 15, 8, 5, 2]
            })
            
            fig = px.pie(contrib_summary, values='Contribution', names='Driver',
                        title='Revenue Contribution by Driver (%)')
            st.plotly_chart(fig, use_container_width=True)
        
        progress.progress(84)
    
    elif selected_module.startswith("7️⃣"):
        module = content["7_optimization"]
        st.markdown(f'<p class="main-header">{module["title"]}</p>', unsafe_allow_html=True)
        
        st.markdown("### 🎯 Learning Objectives")
        for obj in module['learning_objectives']:
            st.markdown(f"- {obj}")
        
        tab1, tab2 = st.tabs(["📐 Statistics View", "📈 Marketing View"])
        
        with tab1:
            st.markdown(module['stats_content'])
            
            st.markdown("### Interactive Budget Optimizer")
            
            total_budget = st.slider("Total Weekly Budget ($)", 50000, 300000, 150000, 10000)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                tv_alloc = st.slider("TV %", 0, 100, 40)
            with col2:
                digital_alloc = st.slider("Digital %", 0, 100, 35)
            with col3:
                social_alloc = st.slider("Social %", 0, 100, 25)
            
            # Normalize
            total_pct = tv_alloc + digital_alloc + social_alloc
            if total_pct > 0:
                tv_pct = tv_alloc / total_pct
                digital_pct = digital_alloc / total_pct
                social_pct = social_alloc / total_pct
            else:
                tv_pct = digital_pct = social_pct = 1/3
            
            tv_spend = total_budget * tv_pct
            digital_spend = total_budget * digital_pct
            social_spend = total_budget * social_pct
            
            # Simulate response (simplified)
            def sim_response(spend, K, S, beta):
                sat = spend**S / (K**S + spend**S)
                return beta * sat * 100000
            
            tv_response = sim_response(tv_spend, 80000, 1.5, 0.5)
            digital_response = sim_response(digital_spend, 50000, 2.0, 0.4)
            social_response = sim_response(social_spend, 30000, 2.0, 0.3)
            
            total_response = tv_response + digital_response + social_response
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("TV Spend", f"${tv_spend:,.0f}")
            with col2:
                st.metric("Digital Spend", f"${digital_spend:,.0f}")
            with col3:
                st.metric("Social Spend", f"${social_spend:,.0f}")
            with col4:
                st.metric("Est. Revenue", f"${total_response:,.0f}")
            
            # Efficiency chart
            alloc_data = pd.DataFrame({
                'Channel': ['TV', 'Digital', 'Social'],
                'Spend': [tv_spend, digital_spend, social_spend],
                'Response': [tv_response, digital_response, social_response],
                'ROI': [tv_response/tv_spend if tv_spend > 0 else 0,
                       digital_response/digital_spend if digital_spend > 0 else 0,
                       social_response/social_spend if social_spend > 0 else 0]
            })
            
            fig = px.bar(alloc_data, x='Channel', y=['Spend', 'Response'],
                        barmode='group', title='Spend vs Response by Channel')
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown(module['marketing_content'])
            
            st.markdown("### Scenario Planning")
            
            scenarios = pd.DataFrame({
                'Scenario': ['Current', 'Optimal', 'TV Focus', 'Digital Focus'],
                'TV': ['40%', '35%', '60%', '20%'],
                'Digital': ['35%', '45%', '25%', '55%'],
                'Social': ['25%', '20%', '15%', '25%'],
                'Est. Revenue': ['$8.2M', '$8.8M', '$7.5M', '$8.5M'],
                'Change': ['—', '+7%', '-9%', '+4%']
            })
            st.table(scenarios)
            
            st.warning("""
            **⚠️ Implementation Guidelines:**
            - Don't shift more than 20-30% of budget at once
            - Run test-and-learn experiments to validate
            - Re-estimate model quarterly with new data
            - Monitor in-market metrics for validation
            """)
        
        progress.progress(100)
    
    # ==========================================================================
    # CODE GENERATOR PAGE
    # ==========================================================================
    elif selected_module == "🔧 Code Generator":
        st.markdown('<p class="main-header">🔧 PyMC Code Generator</p>', unsafe_allow_html=True)
        
        st.markdown("""
        Generate customized PyMC code for your MMM based on your specific variables.
        Select your media channels and control variables below.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Media Channels")
            media_channels = st.multiselect(
                "Select media spend variables",
                ['tv_spend', 'digital_spend', 'social_spend', 'radio_spend', 'print_spend', 'ooh_spend'],
                default=['tv_spend', 'digital_spend', 'social_spend']
            )
        
        with col2:
            st.markdown("### Control Variables")
            control_vars = st.multiselect(
                "Select control variables",
                ['price', 'is_promotion', 'is_holiday', 'distribution', 'competitor_spend', 'economic_index'],
                default=['price', 'is_promotion']
            )
        
        if st.button("🚀 Generate PyMC Code", type="primary"):
            if not media_channels:
                st.error("Please select at least one media channel")
            else:
                code = generate_pymc_code(media_channels, control_vars)
                st.code(code, language='python')
                
                st.download_button(
                    label="📥 Download Python File",
                    data=code,
                    file_name="mmm_pymc_model.py",
                    mime="text/x-python"
                )
        
        st.markdown("---")
        st.markdown("### Next Steps")
        st.info("""
        1. Download the generated code
        2. Install dependencies: `pip install pymc arviz pandas numpy`
        3. Prepare your data matching the schema
        4. Run prior predictive checks
        5. Fit the model and diagnose convergence
        6. Calculate contributions and ROI
        """)


if __name__ == "__main__":
    main()