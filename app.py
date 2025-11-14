# ============================================================
# VOLKSWAGEN EDGE-AI MOBILITY SYSTEM — FINAL VERSION
# ============================================================
import os, math, time, json, collections, numpy as np, pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import networkx as nx
import osmnx as ox
from geopy.geocoders import Nominatim
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from PIL import Image

# ---------------------- CONFIG ----------------------
st.set_page_config("Volkswagen Edge-AI Mobility", layout="wide")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Vehicle profiles
VEHICLES = {
    "Polo":   {"fuel_eff": 18.0, "co2_per_l": 2392, "max_speed": 160},
    "Virtus": {"fuel_eff": 17.0, "co2_per_l": 2392, "max_speed": 170},
    "Taigun": {"fuel_eff": 16.0, "co2_per_l": 2392, "max_speed": 175},
    "Tiguan": {"fuel_eff": 12.0, "co2_per_l": 2392, "max_speed": 200},
}

# Paths (edit for your system)
BEHAV_WEIGHTS = "driver_behaviour_cnn_best.pt"
SAFETY_WEIGHTS = "fusion_safety_best.pt"
IMG_DIR = r"C:\Users\adity\Desktop\New folder (2)\data\self driving car training data\data\IMG"

# ---------------------- MODELS ----------------------
class DriverBehaviourCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(6, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.conv(x)
        return self.fc(x)

class FusionSafetyModel(nn.Module):
    def __init__(self):
        super().__init__()
        base = torch.hub.load("pytorch/vision:v0.14.0", "mobilenet_v2", pretrained=False)
        base.classifier = nn.Identity()
        self.cnn = base
        self.telemetry_fc = nn.Sequential(
            nn.Linear(4, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(1280 + 64, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, 1), nn.Sigmoid()
        )
    def forward(self, img, tel):
        img_f = self.cnn(img)
        tel_f = self.telemetry_fc(tel)
        x = torch.cat([img_f, tel_f], dim=1)
        return self.fc(x)

@st.cache_resource
def load_models():
    beh = DriverBehaviourCNN(num_classes=3)
    if os.path.exists(BEHAV_WEIGHTS):
        beh.load_state_dict(torch.load(BEHAV_WEIGHTS, map_location="cpu"))
    beh.eval()

    saf = FusionSafetyModel()
    if os.path.exists(SAFETY_WEIGHTS):
        saf.load_state_dict(torch.load(SAFETY_WEIGHTS, map_location="cpu"))
    saf.eval()
    return beh, saf

beh_model, saf_model = load_models()

# ---------------------- ROUTING ----------------------
def get_graph(city):
    G = ox.graph_from_place(city, network_type="drive")
    for u,v,d in G.edges(data=True):
        if "length" not in d or d["length"] is None:
            y1,x1 = G.nodes[u]["y"], G.nodes[u]["x"]
            y2,x2 = G.nodes[v]["y"], G.nodes[v]["x"]
            d["length"] = ox.distance.euclidean_dist_vec(y1,x1,y2,x2)
    return G

def geocode(addr):
    loc = Nominatim(user_agent="vw_edge_ai").geocode(addr)
    if not loc: raise ValueError(f"Location not found: {addr}")
    return (loc.latitude, loc.longitude)

def edge_cost_factory(alpha,beta,fuel_eff,G):
    def edge_cost(u,v,attr):
        if isinstance(attr,dict) and "length" not in attr:
            attr = list(attr.values())[0]
        if "length" not in attr:
            y1,x1 = G.nodes[u]["y"], G.nodes[u]["x"]
            y2,x2 = G.nodes[v]["y"], G.nodes[v]["x"]
            attr["length"] = ox.distance.euclidean_dist_vec(y1,x1,y2,x2)
        km = attr["length"]/1000
        fuel = km/max(fuel_eff,1e-6)
        return alpha*km + beta*fuel
    return edge_cost

def heuristic(u,v,G):
    lat1,lon1 = G.nodes[u]["y"], G.nodes[u]["x"]
    lat2,lon2 = G.nodes[v]["y"], G.nodes[v]["x"]
    R=6371
    dlat=math.radians(lat2-lat1); dlon=math.radians(lon2-lon1)
    a=math.sin(dlat/2)**2+math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return 2*R*math.atan2(math.sqrt(a),math.sqrt(1-a))

def route_stats(G,route,fuel_eff,co2_l):
    L=0
    for u,v in zip(route[:-1],route[1:]):
        d=G.get_edge_data(u,v)
        if isinstance(d,dict) and "length" not in d: d=list(d.values())[0]
        L+=d.get("length",0)
    km=L/1000; fuel=km/fuel_eff; co2=fuel*co2_l/1000
    return km,fuel,co2

# ---------------------- UTILS ----------------------
def safety_risk(speed, throttle, brake, steer, vmax):
    risk = 0.0
    risk += max(0, (speed - 0.7*vmax)/(0.3*vmax)) * 0.35
    risk += max(0, abs(steer) - 0.3) / 0.7 * 0.25
    risk += max(0, throttle - 0.9) / 0.1 * 0.20
    risk += max(0, brake - 0.7) / 0.3 * 0.20
    return float(np.clip(risk,0,1))

def synth_motion_window(buf):
    arr=np.array(buf)
    sp,th,br,stg = arr[:,0],arr[:,1],arr[:,2],arr[:,3]
    acc_long=np.diff(sp,prepend=sp[0])*0.3+(th-br)*0.5
    acc_lat=np.clip(stg*sp/100.0,-2.5,2.5)
    acc_z=np.zeros_like(acc_long)
    gyro_z=np.diff(stg,prepend=stg[0])*60.0
    gyro_x=np.zeros_like(gyro_z); gyro_y=np.zeros_like(gyro_z)
    win=np.stack([acc_long,acc_lat,acc_z,gyro_x,gyro_y,gyro_z],axis=1)
    win=StandardScaler().fit_transform(win)
    return win.astype(np.float32)

def co2_rate_gpkm(speed,v):
    base=v["co2_per_l"]/v["fuel_eff"]
    penalty=1.0+0.002*(speed-60)**2
    return base*penalty
def eco_tip(s):
    if s<40: return "Increase speed to 50–70 km/h for efficiency."
    if s<=70: return "Optimal eco range."
    return "Reduce towards 60 km/h."

# ---------------------- APP STATE ----------------------
if "vehicle" not in st.session_state: st.session_state.vehicle=VEHICLES["Polo"]
if "route" not in st.session_state: st.session_state.route={"city":None,"G":None,"nodes":None,"km":0,"fuel":0,"co2":0}
if "telemetry_buf" not in st.session_state:
    st.session_state.telemetry_buf=collections.deque(maxlen=8)
    for _ in range(8): st.session_state.telemetry_buf.append((50.0,0.4,0.0,0.0))

# ---------------------- LAYOUT ----------------------
st.title("Volkswagen Edge-AI Mobility Dashboard")
tab1,tab2,tab3,tab4=st.tabs(["Setup & Route","Safety & Behaviour","Emission Advisor","Summary"])

# ---------- Tab 1 ----------
with tab1:
    c1,c2,c3=st.columns([1.2,1,1])
    with c1:
        model_name=st.selectbox("Select Volkswagen Model",list(VEHICLES.keys()))
    with c2:
        mode=st.radio("Routing Mode",["Eco","Fast"],horizontal=True)
    st.session_state.vehicle=VEHICLES[model_name]
    start=st.text_input("Start location","Shaniwar Wada, Pune")
    end=st.text_input("End location","Viman Nagar, Pune")
    city=st.text_input("City/Region","Pune, India")
    if st.button("Compute Route"):
        G=get_graph(city)
        alpha=1; beta=5 if mode=="Eco" else 1
        edge_cost=edge_cost_factory(alpha,beta,st.session_state.vehicle["fuel_eff"],G)
        s_latlon=geocode(start); e_latlon=geocode(end)
        orig=ox.distance.nearest_nodes(G,s_latlon[1],s_latlon[0])
        dest=ox.distance.nearest_nodes(G,e_latlon[1],e_latlon[0])
        route=nx.astar_path(G,orig,dest,heuristic=lambda u,v=dest:heuristic(u,v,G),weight=edge_cost)
        km,fuel,co2=route_stats(G,route,st.session_state.vehicle["fuel_eff"],st.session_state.vehicle["co2_per_l"])
        st.session_state.route={"city":city,"G":G,"nodes":route,"km":km,"fuel":fuel,"co2":co2}
    if st.session_state.route["nodes"] is not None:
        st.success(f"Distance {st.session_state.route['km']:.2f} km • Fuel {st.session_state.route['fuel']:.2f} L • CO₂ {st.session_state.route['co2']:.2f} kg")
        fig,ax=ox.plot_graph_route(st.session_state.route["G"],st.session_state.route["nodes"],route_color='green',route_linewidth=3,node_size=0,show=False,close=False)
        st.pyplot(fig,use_container_width=True); plt.close(fig)

# ---------- Tab 2 ----------
with tab2:
    v=st.session_state.vehicle
    c1,c2=st.columns([1,1])
    with c1:
        speed=st.slider("Speed (km/h)",0,v["max_speed"],60)
        throttle=st.slider("Throttle",0.0,1.0,0.4,0.01)
        brake=st.slider("Brake",0.0,1.0,0.0,0.01)
        steer=st.slider("Steering",-1.0,1.0,0.0,0.01)
        st.session_state.telemetry_buf.append((speed,throttle,brake,steer))
        risk=safety_risk(speed,throttle,brake,steer,v["max_speed"])
        st.metric("Simulated Risk (real-time)",f"{risk:.2f}")
        # --- Full model button ---
        img_tf=transforms.Compose([transforms.Resize((66,200)),transforms.ToTensor(),transforms.Normalize((0.5,)*3,(0.5,)*3)])
        if st.button("Run Full AI Safety Model"):
            sample=os.listdir(IMG_DIR)[0]
            img=Image.open(os.path.join(IMG_DIR,sample)).convert("RGB")
            x_img=img_tf(img).unsqueeze(0)
            x_tel=torch.tensor([[steer,throttle,brake,speed]],dtype=torch.float32)
            with torch.no_grad():
                pred=saf_model(x_img,x_tel).item()
            st.metric("True AI Risk (image+telemetry)",f"{pred:.3f}")
        # Behaviour
        window=synth_motion_window(list(st.session_state.telemetry_buf))
        x=torch.tensor(window).unsqueeze(0)
        with torch.no_grad():
            probs=torch.softmax(beh_model(x),dim=1).numpy().ravel()
        idx=int(np.argmax(probs)); classes=['AGGRESSIVE','NORMAL','SLOW']
        st.metric("Driver Behaviour",f"{classes[idx]} ({probs[idx]:.2f})")
    with c2:
        win=np.array(st.session_state.telemetry_buf)
        fig,axs=plt.subplots(2,1,figsize=(6,4))
        axs[0].plot(win[:,0]); axs[0].set_title("Speed Window")
        axs[1].plot(win[:,3]); axs[1].set_title("Steering Window")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

# ---------- Tab 3 ----------
with tab3:
    v=st.session_state.vehicle
    sp=st.slider("Speed for CO₂ estimate (km/h)",0,v["max_speed"],60,key="eco_speed")
    gpkm=co2_rate_gpkm(sp,v)
    st.metric("CO₂ Intensity",f"{gpkm:.0f} g/km")
    st.info(eco_tip(sp))
    if st.session_state.route["km"]>0:
        trip_co2=gpkm*st.session_state.route["km"]/1000
        st.metric("Trip CO₂ (at this speed)",f"{trip_co2:.2f} kg")

# ---------- Tab 4 ----------
with tab4:
    r=st.session_state.route
    c1,c2,c3=st.columns(3)
    c1.metric("Distance",f"{r['km']:.2f} km")
    c2.metric("Fuel",f"{r['fuel']:.2f} L")
    c3.metric("CO₂",f"{r['co2']:.2f} kg")
    st.caption("Safety, behaviour, and emission modules run live on telemetry input.")
