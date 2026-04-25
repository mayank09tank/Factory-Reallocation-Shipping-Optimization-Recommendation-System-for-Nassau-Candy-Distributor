import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Nassau Candy - Factory Optimizer", layout="wide", page_icon="🍬")

# ── Constants ────************
FACTORY_COORDS = {
    "Lot's O' Nuts":      {"lat": 32.881893, "lon": -111.768036},
    "Wicked Choccy's":    {"lat": 32.076176, "lon": -81.088371},
    "Sugar Shack":        {"lat": 48.11914,  "lon": -96.18115},
    "Secret Factory":     {"lat": 41.446333, "lon": -90.565487},
    "The Other Factory":  {"lat": 35.1175,   "lon": -89.971107},
}

PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise":  "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows":          "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious":     "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate":         "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel":  "Wicked Choccy's",
    "Laffy Taffy":                        "Sugar Shack",
    "SweeTARTS":                          "Sugar Shack",
    "Nerds":                              "Sugar Shack",
    "Fun Dip":                            "Sugar Shack",
    "Fizzy Lifting Drinks":               "Sugar Shack",
    "Everlasting Gobstopper":             "Secret Factory",
    "Hair Toffee":                        "The Other Factory",
    "Lickable Wallpaper":                 "Secret Factory",
    "Wonka Gum":                          "Secret Factory",
    "Kazookles":                          "The Other Factory",
}

ALL_FACTORIES = list(FACTORY_COORDS.keys())

# ── Data Loading & Feature Engineering ────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(r"Nassau Candy Distributor.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  dayfirst=True)
    df["Lead Time"]  = (df["Ship Date"] - df["Order Date"]).dt.days
    df = df[df["Lead Time"] > 0].copy()
    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY).fillna("Unknown")

    # Haversine distance factory → destination (approx via region centroid)
    region_coords = {
        "Atlantic": (40.0, -74.0), "Gulf": (30.0, -90.0),
        "Interior": (39.0, -95.0), "Pacific": (37.0, -120.0),
    }
    def haversine(lat1, lon1, lat2, lon2):
        R = 3958.8
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlam = np.radians(lon2 - lon1)
        a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

    def get_dist(row):
        fc = FACTORY_COORDS.get(row["Factory"])
        rc = region_coords.get(row["Region"])
        if fc and rc:
            return haversine(fc["lat"], fc["lon"], rc[0], rc[1])
        return np.nan

    df["Distance_Miles"] = df.apply(get_dist, axis=1)
    return df

@st.cache_data
def build_models(df):
    le_ship  = LabelEncoder()
    le_reg   = LabelEncoder()
    le_fact  = LabelEncoder()
    le_prod  = LabelEncoder()

    feat = df[["Ship Mode","Region","Factory","Product Name","Units","Distance_Miles"]].copy()
    feat = feat.dropna()
    idx  = feat.index

    feat["Ship Mode_enc"] = le_ship.fit_transform(feat["Ship Mode"])
    feat["Region_enc"]    = le_reg.fit_transform(feat["Region"])
    feat["Factory_enc"]   = le_fact.fit_transform(feat["Factory"])
    feat["Product_enc"]   = le_prod.fit_transform(feat["Product Name"])

    X = feat[["Ship Mode_enc","Region_enc","Factory_enc","Product_enc","Units","Distance_Miles"]].values
    y = df.loc[idx, "Lead Time"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression":       LinearRegression(),
        "Random Forest":           RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting":       GradientBoostingRegressor(n_estimators=100, random_state=42),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        results[name] = {
            "model": m,
            "RMSE":  round(np.sqrt(mean_squared_error(y_te, pred)), 2),
            "MAE":   round(mean_absolute_error(y_te, pred), 2),
            "R2":    round(r2_score(y_te, pred), 4),
        }

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    encoders  = {"ship": le_ship, "region": le_reg, "factory": le_fact, "product": le_prod}
    return results, best_name, encoders

def predict_lead_time(model, encoders, ship_mode, region, factory, product, units, df):
    region_coords = {
        "Atlantic": (40.0, -74.0), "Gulf": (30.0, -90.0),
        "Interior": (39.0, -95.0), "Pacific": (37.0, -120.0),
    }
    def haversine(lat1, lon1, lat2, lon2):
        R = 3958.8
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlam = np.radians(lon2 - lon1)
        a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

    fc = FACTORY_COORDS.get(factory, {"lat": 39.0, "lon": -95.0})
    rc = region_coords.get(region, (39.0, -95.0))
    dist = haversine(fc["lat"], fc["lon"], rc[0], rc[1])

    def safe_encode(enc, val):
        if val in enc.classes_:
            return enc.transform([val])[0]
        return 0

    X = np.array([[
        safe_encode(encoders["ship"],    ship_mode),
        safe_encode(encoders["region"],  region),
        safe_encode(encoders["factory"], factory),
        safe_encode(encoders["product"], product),
        units, dist
    ]])
    return model.predict(X)[0]

# ── Load ───────────────────────────────────────────────────────────────────────
df = load_data()
model_results, best_model_name, encoders = build_models(df)
best_model = model_results[best_model_name]["model"]

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat_03.jpg/1px-transparent.png", width=1)
st.sidebar.title(" Nassau Candy")
st.sidebar.markdown("**Factory Optimization Suite**")
st.sidebar.divider()

page = st.sidebar.radio("Navigate", [
    " Overview & EDA",
    " Factory Optimizer",
    " What-If Scenario",
    " Recommendations",
    " Risk & Impact",
])

st.sidebar.divider()
st.sidebar.subheader("Filters")
regions    = ["All"] + sorted(df["Region"].dropna().unique().tolist())
ship_modes = ["All"] + sorted(df["Ship Mode"].dropna().unique().tolist())
sel_region = st.sidebar.selectbox("Region", regions)
sel_ship   = st.sidebar.selectbox("Ship Mode", ship_modes)

fdf = df.copy()
if sel_region != "All":
    fdf = fdf[fdf["Region"] == sel_region]
if sel_ship != "All":
    fdf = fdf[fdf["Ship Mode"] == sel_ship]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Overview & EDA
# ══════════════════════════════════════════════════════════════════════════════
if page == " Overview & EDA":
    st.title(" Nassau Candy – Overview & EDA")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders",    f"{fdf['Order ID'].nunique():,}")
    c2.metric("Total Revenue",   f"${fdf['Sales'].sum():,.0f}")
    c3.metric("Total Profit",    f"${fdf['Gross Profit'].sum():,.0f}")
    c4.metric("Avg Lead Time",   f"{fdf['Lead Time'].mean():.1f} days")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Lead Time by Ship Mode")
        fig = px.box(fdf, x="Ship Mode", y="Lead Time", color="Ship Mode",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Lead Time by Region")
        fig = px.box(fdf, x="Region", y="Lead Time", color="Region",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Sales by Division")
        div_sales = fdf.groupby("Division")["Sales"].sum().reset_index()
        fig = px.pie(div_sales, names="Division", values="Sales",
                     color_discrete_sequence=px.colors.qualitative.Bold)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Avg Lead Time by Factory")
        fact_lt = fdf.groupby("Factory")["Lead Time"].mean().reset_index().sort_values("Lead Time")
        fig = px.bar(fact_lt, x="Lead Time", y="Factory", orientation="h",
                     color="Lead Time", color_continuous_scale="RdYlGn_r")
        fig.update_layout(height=350, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Revenue Trend")
    fdf["Month"] = fdf["Order Date"].dt.to_period("M").astype(str)
    monthly = fdf.groupby("Month")["Sales"].sum().reset_index()
    fig = px.line(monthly, x="Month", y="Sales", markers=True,
                  color_discrete_sequence=["#636EFA"])
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Performance Comparison")
    perf = pd.DataFrame({k: {m: v for m, v in vals.items() if m != "model"}
                         for k, vals in model_results.items()}).T.reset_index()
    perf.columns = ["Model", "RMSE", "MAE", "R2"]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="RMSE", x=perf["Model"], y=perf["RMSE"], marker_color="#EF553B"))
    fig.add_trace(go.Bar(name="MAE",  x=perf["Model"], y=perf["MAE"],  marker_color="#00CC96"))
    fig.update_layout(barmode="group", height=350,
                      title=f"Best Model: {best_model_name} ")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Factory Optimizer
# ══════════════════════════════════════════════════════════════════════════════
elif page == " Factory Optimizer":
    st.title(" Factory Optimization Simulator")
    st.markdown(f"Using **{best_model_name}** (best model) for predictions.")

    col1, col2 = st.columns([1, 2])
    with col1:
        product   = st.selectbox("Product", sorted(PRODUCT_FACTORY.keys()))
        region    = st.selectbox("Destination Region", ["Atlantic","Gulf","Interior","Pacific"])
        ship_mode = st.selectbox("Ship Mode", sorted(df["Ship Mode"].unique()))
        units     = st.slider("Units", 1, 20, 3)
        run       = st.button("🔍 Simulate All Factories", use_container_width=True)

    with col2:
        if run:
            current_factory = PRODUCT_FACTORY.get(product, ALL_FACTORIES[0])
            rows = []
            for factory in ALL_FACTORIES:
                lt = predict_lead_time(best_model, encoders, ship_mode, region,
                                       factory, product, units, df)
                rows.append({"Factory": factory, "Predicted Lead Time (days)": round(lt, 1),
                              "Current": " Current" if factory == current_factory else ""})
            sim_df = pd.DataFrame(rows).sort_values("Predicted Lead Time (days)")
            sim_df["Rank"] = range(1, len(sim_df)+1)

            fig = px.bar(sim_df, x="Factory", y="Predicted Lead Time (days)",
                         color="Predicted Lead Time (days)",
                         color_continuous_scale="RdYlGn_r",
                         text="Predicted Lead Time (days)")
            fig.update_traces(texttemplate="%{text:.1f}d", textposition="outside")
            fig.update_layout(height=400, coloraxis_showscale=False,
                              title=f"Lead Time Simulation – {product}")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(sim_df[["Rank","Factory","Predicted Lead Time (days)","Current"]],
                         use_container_width=True, hide_index=True)

            best_alt = sim_df.iloc[0]
            curr_lt  = sim_df[sim_df["Factory"] == current_factory]["Predicted Lead Time (days)"].values[0]
            saving   = curr_lt - best_alt["Predicted Lead Time (days)"]
            if saving > 0:
                st.success(f"💡 Switching to **{best_alt['Factory']}** saves **{saving:.1f} days** vs current factory.")
        else:
            st.info("Configure options on the left and click **Simulate All Factories**.")

    st.divider()
    st.subheader("Factory Locations Map")
    map_df = pd.DataFrame([
        {"Factory": k, "lat": v["lat"], "lon": v["lon"]}
        for k, v in FACTORY_COORDS.items()
    ])
    fig = px.scatter_mapbox(map_df, lat="lat", lon="lon", text="Factory",
                            zoom=3, height=400, size_max=15,
                            color="Factory",
                            mapbox_style="open-street-map")
    fig.update_traces(marker=dict(size=14))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – What-If Scenario
# ══════════════════════════════════════════════════════════════════════════════
elif page == " What-If Scenario":
    st.title(" What-If Scenario Analysis")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Current Assignment")
        product_wi   = st.selectbox("Product", sorted(PRODUCT_FACTORY.keys()), key="wi_prod")
        region_wi    = st.selectbox("Region",  ["Atlantic","Gulf","Interior","Pacific"], key="wi_reg")
        ship_wi      = st.selectbox("Ship Mode", sorted(df["Ship Mode"].unique()), key="wi_ship")
        units_wi     = st.slider("Units", 1, 20, 3, key="wi_units")
        current_fact = PRODUCT_FACTORY.get(product_wi)
        st.info(f"Current Factory: **{current_fact}**")

    with col2:
        st.subheader("Proposed Assignment")
        alt_factory = st.selectbox("Alternative Factory", ALL_FACTORIES, key="wi_alt")
        priority    = st.slider("Optimization Priority (0=Speed, 1=Profit)", 0.0, 1.0, 0.5, 0.1)

    if st.button(" Run Comparison", use_container_width=True):
        lt_curr = predict_lead_time(best_model, encoders, ship_wi, region_wi,
                                    current_fact, product_wi, units_wi, df)
        lt_alt  = predict_lead_time(best_model, encoders, ship_wi, region_wi,
                                    alt_factory, product_wi, units_wi, df)

        avg_profit_per_day = df[df["Product Name"] == product_wi]["Gross Profit"].mean() / \
                             max(df[df["Product Name"] == product_wi]["Lead Time"].mean(), 1)
        profit_impact = (lt_curr - lt_alt) * avg_profit_per_day * (1 - priority)
        speed_score   = max(0, (lt_curr - lt_alt) / max(lt_curr, 1)) * 100
        composite     = speed_score * (1 - priority) + (profit_impact > 0) * 50 * priority

        c1, c2, c3 = st.columns(3)
        c1.metric("Current Lead Time",  f"{lt_curr:.1f} days")
        c2.metric("Proposed Lead Time", f"{lt_alt:.1f} days",
                  delta=f"{lt_alt - lt_curr:.1f} days")
        c3.metric("Est. Profit Impact", f"${profit_impact:+.2f}")

        fig = go.Figure(go.Bar(
            x=["Current Factory", "Alternative Factory"],
            y=[lt_curr, lt_alt],
            marker_color=["#EF553B", "#00CC96"],
            text=[f"{lt_curr:.1f}d", f"{lt_alt:.1f}d"],
            textposition="outside"
        ))
        fig.update_layout(title="Lead Time Comparison", height=350, yaxis_title="Days")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Scenario Summary")
        improvement = lt_curr - lt_alt
        if improvement > 0:
            st.success(f" Switching to **{alt_factory}** reduces lead time by **{improvement:.1f} days** ({improvement/lt_curr*100:.1f}%)")
        elif improvement < 0:
            st.warning(f" Switching to **{alt_factory}** increases lead time by **{abs(improvement):.1f} days**")
        else:
            st.info("No change in predicted lead time.")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=round(composite, 1),
            title={"text": "Scenario Confidence Score"},
            gauge={"axis": {"range": [0, 100]},
                   "bar":  {"color": "#636EFA"},
                   "steps": [{"range": [0,40],  "color": "#FFCCCC"},
                              {"range": [40,70], "color": "#FFFFCC"},
                              {"range": [70,100],"color": "#CCFFCC"}]}
        ))
        gauge.update_layout(height=300)
        st.plotly_chart(gauge, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – Recommendations
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏆 Recommendations":
    st.title("🏆 Factory Reassignment Recommendations")

    top_n = st.slider("Top N Recommendations", 3, 15, 8)

    with st.spinner("Generating recommendations..."):
        region_list = ["Atlantic","Gulf","Interior","Pacific"]
        recs = []
        for product, curr_factory in PRODUCT_FACTORY.items():
            for region in region_list:
                curr_lt = predict_lead_time(best_model, encoders, "Standard Class",
                                            region, curr_factory, product, 3, df)
                for alt in ALL_FACTORIES:
                    if alt == curr_factory:
                        continue
                    alt_lt = predict_lead_time(best_model, encoders, "Standard Class",
                                               region, alt, product, 3, df)
                    saving = curr_lt - alt_lt
                    if saving > 0:
                        avg_gp = df[df["Product Name"] == product]["Gross Profit"].mean()
                        recs.append({
                            "Product":          product,
                            "Region":           region,
                            "Current Factory":  curr_factory,
                            "Recommended":      alt,
                            "Current LT (d)":   round(curr_lt, 1),
                            "New LT (d)":       round(alt_lt, 1),
                            "Saving (d)":       round(saving, 1),
                            "Saving (%)":       round(saving / curr_lt * 100, 1),
                            "Avg Gross Profit": round(avg_gp, 2),
                        })

        rec_df = pd.DataFrame(recs).sort_values("Saving (d)", ascending=False).head(top_n)

    st.dataframe(rec_df.reset_index(drop=True), use_container_width=True)

    st.subheader("Lead Time Reduction by Recommendation")
    fig = px.bar(rec_df, x="Saving (d)", y="Product", color="Region",
                 orientation="h", text="Saving (%)",
                 color_discrete_sequence=px.colors.qualitative.Set1)
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=max(300, top_n * 45), xaxis_title="Days Saved")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Route Clustering (K-Means)")
    cluster_df = df.groupby(["Factory","Region"]).agg(
        Avg_Lead_Time=("Lead Time","mean"),
        Total_Sales=("Sales","sum"),
        Order_Count=("Order ID","count")
    ).reset_index()

    if len(cluster_df) >= 4:
        km = KMeans(n_clusters=min(4, len(cluster_df)), random_state=42, n_init=10)
        cluster_df["Cluster"] = km.fit_predict(
            cluster_df[["Avg_Lead_Time","Total_Sales","Order_Count"]]
        ).astype(str)
        fig = px.scatter(cluster_df, x="Avg_Lead_Time", y="Total_Sales",
                         color="Cluster", size="Order_Count",
                         hover_data=["Factory","Region"],
                         color_discrete_sequence=px.colors.qualitative.Bold,
                         title="Route Clusters by Performance")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – Risk & Impact
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚠️ Risk & Impact":
    st.title("⚠️ Risk & Impact Panel")

    st.subheader("Profit Impact by Factory")
    fact_profit = fdf.groupby("Factory").agg(
        Total_Profit=("Gross Profit","sum"),
        Avg_Lead_Time=("Lead Time","mean"),
        Orders=("Order ID","count")
    ).reset_index()

    fig = px.scatter(fact_profit, x="Avg_Lead_Time", y="Total_Profit",
                     size="Orders", color="Factory", text="Factory",
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     title="Profit vs Lead Time per Factory")
    fig.update_traces(textposition="top center")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("High-Risk Routes (Slow + Low Profit)")
    route_df = fdf.groupby(["Factory","Region"]).agg(
        Avg_Lead_Time=("Lead Time","mean"),
        Avg_Profit=("Gross Profit","mean"),
        Orders=("Order ID","count")
    ).reset_index()

    lt_thresh = route_df["Avg_Lead_Time"].quantile(0.75)
    gp_thresh = route_df["Avg_Profit"].quantile(0.25)
    risky = route_df[(route_df["Avg_Lead_Time"] >= lt_thresh) &
                     (route_df["Avg_Profit"] <= gp_thresh)].copy()

    if not risky.empty:
        st.error(f" {len(risky)} high-risk route(s) identified (slow delivery + low profit):")
        st.dataframe(risky.sort_values("Avg_Lead_Time", ascending=False).reset_index(drop=True),
                     use_container_width=True)
    else:
        st.success(" No high-risk routes detected under current filters.")

    st.subheader("Lead Time Distribution Heatmap")
    heat_df = fdf.groupby(["Factory","Region"])["Lead Time"].mean().reset_index()
    heat_pivot = heat_df.pivot(index="Factory", columns="Region", values="Lead Time")
    fig = px.imshow(heat_pivot, color_continuous_scale="RdYlGn_r",
                    title="Avg Lead Time (days) – Factory × Region",
                    text_auto=".1f")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Profit Sensitivity by Ship Mode")
    ship_profit = fdf.groupby("Ship Mode").agg(
        Avg_Profit=("Gross Profit","mean"),
        Avg_Lead_Time=("Lead Time","mean")
    ).reset_index()
    fig = px.bar(ship_profit, x="Ship Mode", y="Avg_Profit",
                 color="Avg_Lead_Time", color_continuous_scale="RdYlGn_r",
                 title="Avg Gross Profit by Ship Mode (colored by Lead Time)")
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("KPI Summary")
    k1, k2, k3, k4 = st.columns(4)
    best_factory = fact_profit.loc[fact_profit["Avg_Lead_Time"].idxmin(), "Factory"]
    worst_factory = fact_profit.loc[fact_profit["Avg_Lead_Time"].idxmax(), "Factory"]
    k1.metric("Fastest Factory",  best_factory)
    k2.metric("Slowest Factory",  worst_factory)
    k3.metric("Avg Lead Time",    f"{fdf['Lead Time'].mean():.1f} days")
    k4.metric("Profit Margin",    f"{(fdf['Gross Profit'].sum()/fdf['Sales'].sum()*100):.1f}%")
