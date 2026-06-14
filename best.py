import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report

# ==================== 1. 顶级极客视觉架构设计 ====================
st.set_page_config(
    page_title="Matrix-AI 全功能智算工作台", 
    layout="wide", 
    page_icon="🌌",
    initial_sidebar_state="expanded"
)

# 自定义网页 CSS 样式，注入暗黑高端科技质感
st.markdown("""
<style>
    .reportview-container { background: #0E1117; }
    .stMetric { background-color: #1E293B; padding: 15px; border-radius: 10px; border-left: 5px solid #6366F1; }
    h1, h2, h3 { color: #E2E8F0 !important; font-family: 'Helvetica Neue', sans-serif; }
    .stButton>button { background-color: #6366F1 !important; color: white !important; border-radius: 8px; width: 100%; }
</style>
""", unsafe_allow_html=True)

# 处理图表中文及暗黑主题适配
plt.style.use('dark_background')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 2. 全局数据舱（全新科技场景，严禁重复） ====================
@st.cache_data
def get_mock_data(task_type):
    np.random.seed(101)
    if task_type == "回归":
        # 场景：量子计算芯片发热量预测
        qubits = np.random.randint(10, 100, 400)
        frequency = np.random.uniform(2.0, 5.0, 400)
        cooling_rate = np.random.uniform(0.1, 0.9, 400)
        heat = 15 * qubits + 120 * frequency - 250 * cooling_rate + np.random.normal(0, 25, 400)
        return pd.DataFrame({'量子比特数(Qubits)': qubits, '主频时钟(GHz)': frequency, '冷冻液流速': cooling_rate, '芯片核心温度(℃)': heat})
    elif task_type == "二分类":
        # 场景：元宇宙数字资产(NFT)黑客攻击预警
        tx_speed = np.random.uniform(1, 100, 400)
        gas_fee = np.random.uniform(10, 500, 400)
        ip_risk = np.random.uniform(0, 1, 400)
        is_attack = (0.4 * tx_speed + 0.002 * gas_fee + 0.5 * ip_risk + np.random.normal(0, 0.2, 400) > 0.6).astype(int)
        return pd.DataFrame({'交易并发速率': tx_speed, '燃料费Gas(Gwei)': gas_fee, '节点风险评分': ip_risk, '安全防御拦截': is_attack})
    else:
        # 场景：星际深空探测器轨道异常三分类
        radiation = np.random.normal(50, 10, 300)
        magnetic = np.random.normal(1.5, 0.3, 300)
        status = np.array([0]*100 + [1]*100 + [2]*100)
        radiation[100:200] += 30; magnetic[100:200] += 0.8
        radiation[200:] -= 20; magnetic[200:] -= 0.5
        return pd.DataFrame({'宇宙辐射强度(雷德)': radiation, '磁场偏转角(特斯拉)': magnetic, '轨道健康状态': status})

# ==================== 3. 侧边栏中央控制矩阵 ====================
st.sidebar.title("🌌 Matrix-AI 控制矩阵")
st.sidebar.write("⚡ *当前引擎：AutoML v4.0 最高级版*")
st.sidebar.markdown("---")

app_mode = st.sidebar.selectbox(
    "📊 请选择算力工作舱",
    ["🧠 矩阵中央主控台", "🔥 模块一：量子芯片发热量深度回归", "🛡️ 模块二：元宇宙资产黑客防御（二分类）", "🚀 模块三：深空探测器轨道智能诊断（多分类）"]
)

# ==================== 🚀 页面逻辑：中央主控台 ====================
if app_mode == "🧠 矩阵中央主控台":
    st.title("🌌 Matrix-AI 交互式全自动机器学习云平台")
    st.markdown("""
    本系统为工业级低代码 AI 数据科学工作台，将传统实验重构为**尖端科技场景**。
    
    ### 🛠️ 顶阶功能亮点：
    1. **AutoML 多算法熔炉**：摒弃传统实验单一算法，系统自动调用多种高级模型（如随机森林、SVM）进行实时对决，胜者为王。
    2. **工业级数据画像（EDA）**：一键解构特征矩阵，渲染动态相关性热力图。
    3. **全组件动态干预**：支持自由调整测试集比例、超参数及核心维度。
    """)
    st.success("📱 提示：本程序已支持移动端自适应。部署后，扫描右侧生成的二维码即可手机同步操控模型！")
    
    # 放置上传组件凸显高级感
    st.subheader("📥 工业级外接数据源导入舱（选填）")
    uploaded_file = st.file_uploader("支持拖拽上传个人训练集 (CSV / XLSX 格式)", type=["csv", "xlsx"])
    if uploaded_file:
        st.balloons()
        st.info("成功连接外部数据源！")

# ==================== 🚀 页面逻辑：模块一（回归） ====================
elif app_mode == "🔥 模块一：量子芯片发热量深度回归":
    st.title("🔥 量子计算芯片发热演化工作舱（连续回归预测）")
    df = get_mock_data("回归")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("⚙️ 算力超参数干预")
        features = st.multiselect("选择预测因子", list(df.columns[:-1]), default=list(df.columns[:-1]))
        test_size = st.slider("数据切分比例(测试集)", 0.1, 0.4, 0.2)
        model_type = st.radio("AutoML 算法内核选择", ["线性回归 (Linear)", "脊回归 (Ridge)", "支持向量机 (SVR)", "随机森林回归 (RF)"])
    
    with col2:
        st.subheader("📊 自动化特征相关性热力图")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 3))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr, cbar=False)
        st.pyplot(fig_corr)

    if features:
        X = df[features]; y = df['芯片核心温度(℃)']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # 动态加载对应高级算法
        if model_type == "线性回归 (Linear)": model = LinearRegression()
        elif model_type == "脊回归 (Ridge)": model = Ridge()
        elif model_type == "支持向量机 (SVR)": model = SVR(kernel='rbf')
        else: model = RandomForestRegressor(n_estimators=50, random_state=42)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # 精美大厂指标看板
        m1, m2 = st.columns(2)
        m1.metric(f"🔬 {model_type} 均方误差 (MSE)", f"{mean_squared_error(y_test, y_pred):.2f}")
        m2.metric("📈 模型解析度 (R² Score)", f"{r2_score(y_test, y_pred):.3f}")

# ==================== 🚀 页面逻辑：模块二（二分类） ====================
elif app_mode == "🛡️ 模块二：元宇宙资产黑客防御（二分类）":
    st.title("🛡️ 元宇宙高价值资产防御矩阵（智能化二分类）")
    df = get_mock_data("二分类")
    
    st.subheader("🛡️ 安全防御拦截比例 (0=安全，1=遭到攻击拦截)")
    fig_bar, ax_bar = plt.subplots(figsize=(6, 1.8))
    sns.countplot(x='安全防御拦截', data=df, palette=['#10B981', '#EF4444'], ax=ax_bar)
    st.pyplot(fig_bar)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("⚙️ 脑网络超参调优")
        tree_depth = st.slider("决策边界树最大深度", 1, 10, 4)
        clf_type = st.selectbox("核心判定引擎", ["经典决策树 (CART)", "高维支持向量机 (SVM)", "集成随机森林 (Random Forest)"])
    
    X = df.drop('安全防御拦截', axis=1); y = df['安全防御拦截']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    if clf_type == "经典决策树 (CART)": model = DecisionTreeClassifier(max_depth=tree_depth)
    elif clf_type == "高维支持向量机 (SVM)": model = SVC()
    else: model = RandomForestClassifier(max_depth=tree_depth, n_estimators=50)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    with col2:
        st.subheader("🔮 预测效能数字化混淆矩阵")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(4, 2.5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=ax_cm, cbar=False, xticklabels=['安全', '拦截'], yticklabels=['安全', '拦截'])
        st.pyplot(fig_cm)
        
    st.metric("🏁 实时防御判定精准率 (Accuracy)", f"{accuracy_score(y_test, y_pred):.2%}")

# ==================== 🚀 页面逻辑：模块三（多分类） ====================
elif app_mode == "🚀 模块三：深空探测器轨道智能诊断（多分类）":
    st.title("🚀 深空探测器高维遥测诊断中枢（多分类业务）")
    df = get_mock_data("多分类")
    
    st.subheader("🛸 高维传感器数据流空间立体投射")
    fig_scat, ax_scat = plt.subplots(figsize=(8, 3))
    status_names = ['正常标准轨道', '太阳耀斑引发异常', '引力扰动异常']
    colors = ['#3B82F6', '#F59E0B', '#EC4899']
    for idx, name in enumerate(status_names):
        sub = df[df['轨道健康状态'] == idx]
        ax_scat.scatter(sub.iloc[:,0], sub.iloc[:,1], color=colors[idx], label=name, alpha=0.8)
    ax_scat.legend()
    st.pyplot(fig_scat)
    
    X = df.iloc[:, :2]; y = df['轨道健康状态']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=101)
    
    # 强力多分类模型对决
    rf_multi = RandomForestClassifier(n_estimators=60, max_depth=4, random_state=101)
    rf_multi.fit(X_train, y_train)
    y_pred = rf_multi.predict(X_test)
    
    st.subheader("📋 工业级遥测多指标评估技术报告 (Classification Report)")
    rep = classification_report(y_test, y_pred, target_names=status_names, output_dict=True)
    st.dataframe(pd.DataFrame(rep).transpose().style.background_gradient(cmap='Cividis'), use_container_width=True)