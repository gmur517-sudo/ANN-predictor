import gradio as gr
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─── Auto-train if model not found ───────────────────────────────────────────
if not os.path.exists("model.joblib") or not os.path.exists("scaler.joblib"):
    print("Model not found — training now...")
    from train_ann import train
    train()

model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

# ─── Prediction logic ─────────────────────────────────────────────────────────
def predict_student(attendance, assignment, quiz, mid, study_hours):
    data = np.array([[attendance, assignment, quiz, mid, study_hours]])
    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)[0]
    proba = model.predict_proba(data_scaled)[0]

    pass_prob = proba[1] * 100
    fail_prob = proba[0] * 100

    # ── Score breakdown chart ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor('#0f0f1a')

    # Bar chart — input values
    categories = ['Attendance', 'Assignment', 'Quiz', 'Mid Exam', 'Study\nHours×8']
    values = [attendance, assignment, quiz, mid, study_hours * 8]
    colors = ['#6366f1', '#8b5cf6', '#a78bfa', '#c4b5fd', '#ddd6fe']

    ax1 = axes[0]
    ax1.set_facecolor('#1a1a2e')
    bars = ax1.bar(categories, values, color=colors, edgecolor='#2d2d4e', linewidth=0.8, width=0.6)
    ax1.set_ylim(0, 110)
    ax1.set_title('Input Score Breakdown', color='white', fontsize=12, fontweight='bold', pad=10)
    ax1.tick_params(colors='#aaa', labelsize=8)
    ax1.spines[:].set_color('#2d2d4e')
    ax1.yaxis.label.set_color('white')
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 str(val), ha='center', va='bottom', color='white', fontsize=9)

    # Donut chart — Pass/Fail probability
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    wedge_colors = ['#ef4444', '#22c55e'] if prediction == 1 else ['#ef4444', '#22c55e']
    sizes = [fail_prob, pass_prob]
    explode = (0.03, 0.03)
    wedges, texts, autotexts = ax2.pie(
        sizes, explode=explode, labels=['Fail', 'Pass'],
        colors=['#ef4444', '#22c55e'], autopct='%1.1f%%',
        startangle=90, textprops={'color': 'white', 'fontsize': 10},
        wedgeprops={'edgecolor': '#0f0f1a', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight('bold')
    centre_circle = plt.Circle((0, 0), 0.55, fc='#1a1a2e')
    ax2.add_artist(centre_circle)
    ax2.set_title('Pass / Fail Probability', color='white', fontsize=12, fontweight='bold', pad=10)

    plt.tight_layout(pad=2)

    # ── Result message ─────────────────────────────────────────────────────────
    if prediction == 1:
        if pass_prob >= 80:
            grade = "🏆 Excellent — High Performer"
        elif pass_prob >= 60:
            grade = "✅ Good — Likely to Pass"
        else:
            grade = "⚠️ Borderline Pass"
    else:
        if fail_prob >= 80:
            grade = "❌ High Risk — Needs Urgent Improvement"
        else:
            grade = "⚠️ At Risk — Improvement Needed"

    result_label = "✅  PASS" if prediction == 1 else "❌  FAIL"

    summary = (
        f"**Prediction: {result_label}**\n\n"
        f"**Grade Status:** {grade}\n\n"
        f"📊 Pass Probability: `{pass_prob:.1f}%`\n"
        f"📊 Fail Probability: `{fail_prob:.1f}%`\n\n"
        f"---\n"
        f"**Input Summary:**\n"
        f"- Attendance: {attendance}%\n"
        f"- Assignment: {assignment}/100\n"
        f"- Quiz: {quiz}/100\n"
        f"- Mid Exam: {mid}/100\n"
        f"- Daily Study Hours: {study_hours}h"
    )

    return summary, fig


# ─── Custom CSS ───────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

* { box-sizing: border-box; }

body, .gradio-container {
    background: #0a0a14 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e2e2f0 !important;
}

.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #c4b5fd !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 16px !important;
    padding: 12px 32px !important;
    border-radius: 8px !important;
    transition: all 0.3s ease !important;
}

.gr-button-primary:hover {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
}

label {
    color: #a5b4fc !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

input[type=number] {
    background: #1a1a2e !important;
    border: 1px solid #2d2d4e !important;
    color: #e2e2f0 !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

input[type=number]:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2) !important;
}

.gr-box, .gr-form {
    background: #12121f !important;
    border: 1px solid #1e1e35 !important;
    border-radius: 12px !important;
}

.output-markdown {
    background: #12121f !important;
    border: 1px solid #1e1e35 !important;
    border-radius: 12px !important;
    padding: 16px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e2e2f0 !important;
}

footer { display: none !important; }
"""

# ─── Gradio Interface ─────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="ANN Student Result Predictor") as demo:

    gr.HTML("""
    <div style="text-align:center; padding: 32px 0 16px; background: linear-gradient(135deg, #0f0f1a 0%, #1a0a2e 100%); border-radius:16px; margin-bottom:24px; border:1px solid #1e1e35;">
        <div style="font-size:48px; margin-bottom:8px;">🎓</div>
        <h1 style="font-size:28px; font-weight:700; color:#c4b5fd; margin:0; font-family:'Space Grotesk',sans-serif; letter-spacing:-0.5px;">
            ANN Student Result Predictor
        </h1>
        <p style="color:#6b7280; font-size:14px; margin-top:8px; font-family:'Space Grotesk',sans-serif;">
            Artificial Neural Network · Multi-Layer Perceptron · Scikit-learn
        </p>
        <div style="display:flex; justify-content:center; gap:16px; margin-top:16px; flex-wrap:wrap;">
            <span style="background:#1a1a2e; border:1px solid #2d2d4e; color:#a5b4fc; padding:4px 14px; border-radius:20px; font-size:12px; font-family:'JetBrains Mono',monospace;">MLP Classifier</span>
            <span style="background:#1a1a2e; border:1px solid #2d2d4e; color:#a5b4fc; padding:4px 14px; border-radius:20px; font-size:12px; font-family:'JetBrains Mono',monospace;">3 Hidden Layers</span>
            <span style="background:#1a1a2e; border:1px solid #2d2d4e; color:#a5b4fc; padding:4px 14px; border-radius:20px; font-size:12px; font-family:'JetBrains Mono',monospace;">ReLU · Adam</span>
        </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML('<p style="color:#8b5cf6; font-weight:600; font-size:13px; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:12px;">📥 Student Input Data</p>')

            attendance = gr.Slider(minimum=0, maximum=100, value=75, step=1, label="Attendance (%)")
            assignment = gr.Slider(minimum=0, maximum=100, value=70, step=1, label="Assignment Marks")
            quiz = gr.Slider(minimum=0, maximum=100, value=65, step=1, label="Quiz Marks")
            mid = gr.Slider(minimum=0, maximum=100, value=60, step=1, label="Mid Exam Marks")
            study_hours = gr.Slider(minimum=0, maximum=12, value=4, step=1, label="Daily Study Hours")

            btn = gr.Button("🔮  Predict Result", variant="primary", size="lg")

        with gr.Column(scale=1):
            gr.HTML('<p style="color:#8b5cf6; font-weight:600; font-size:13px; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:12px;">📤 Prediction Output</p>')
            result_md = gr.Markdown(value="_Enter student data and click Predict_")
            chart = gr.Plot(label="Score Analysis")

    btn.click(
        fn=predict_student,
        inputs=[attendance, assignment, quiz, mid, study_hours],
        outputs=[result_md, chart]
    )

    gr.HTML("""
    <div style="margin-top:32px; padding:20px; background:#12121f; border:1px solid #1e1e35; border-radius:12px;">
        <p style="color:#6b7280; font-size:12px; text-align:center; font-family:'Space Grotesk',sans-serif; margin:0;">
            🧠 <strong style="color:#a5b4fc;">How it works:</strong> 
            The ANN analyzes attendance, assignment, quiz, mid exam scores and study hours 
            through 3 hidden layers (64→32→16 neurons) with ReLU activation to predict Pass/Fail with probability.
        </p>
    </div>
    """)

if __name__ == "__main__":
    demo.launch()
