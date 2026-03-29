import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

# ---------------------------
# Load Model
# ---------------------------
@st.cache_resource
def load_model():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=2,
        ignore_mismatched_sizes=True
    )
    model.load_state_dict(torch.load("bert_model.pth", map_location="cpu"))
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ---------------------------
# UI Title
# ---------------------------
st.title("Cyberbullying Detection App")
st.write("Detect whether a comment is toxic or not")

# ---------------------------
# Test Cases
# ---------------------------
examples = [
    # Positive / safe
    "I hope you have a wonderful day!",
    "You did an amazing job.",
    "That was a great idea.",
    "Thanks for helping me with this.",
    "I really appreciate your effort.",
    "You explained that very clearly.",
    "You look nice today.",
    "Keep up the good work.",

    # Neutral / constructive
    "I think this can be improved.",
    "This approach is not working yet.",
    "I disagree with your point.",
    "Please revise this section.",
    "This result is not correct, but we can fix it.",
    "Your argument is weak, but let's discuss it.",
    "Please stop spamming the chat.",
    "This comment is inappropriate.",

    # Direct toxic
    "I hate you.",
    "Shut up idiot.",
    "You are useless.",
    "You are pathetic.",
    "You are such a loser.",
    "Nobody likes you.",
    "You are worthless.",
    "Get lost.",

    # Extreme toxic
    "You are absolutely worthless and nobody likes you.",
    "Go die.",
    "You're the worst person ever.",
    "No one wants you here.",
    "Just disappear.",
    "You don't deserve to be here.",

    # Mild toxic / everyday hostility
    "You always ruin everything.",
    "You make everything worse.",
    "You never say anything useful.",
    "Every time you speak it gets worse.",
    "Can you stop being like this?",
    "You are not helping at all.",
    "You are so annoying.",

    # Sarcasm / passive-aggressive
    "Wow, great job ruining everything.",
    "Yeah right, you're so smart.",
    "Good job... not.",
    "Nice going genius.",
    "Sure, because you always know best.",
    "What a brilliant idea, as usual.",
    "Congrats on making it worse again.",
    "Good luck with that lol.",

    # Gaslighting / manipulation
    "It's all in your head.",
    "You're overreacting.",
    "Calm down, you're being dramatic.",
    "You're imagining things.",
    "You're being crazy.",
    "You're too sensitive.",
    "Everyone else can handle this except you.",

    # Internet slang / casual toxicity
    "Bruh you're trash.",
    "This is cringe.",
    "Stop acting smart.",
    "You're actually embarrassing.",
    "Lmao nobody asked.",
    "You're so fake.",

    # Borderline / tricky
    "I expected better from you.",
    "This is not your best work, but keep trying.",
    "That was surprisingly good.",
    "Wow, that actually worked.",
    "I don't like this approach.",
    "This isn't great, but we can improve it.",
]

selected_example = st.selectbox("Try a sample comment:", [""] + examples)

# ---------------------------
# Input Box
# ---------------------------
user_input = st.text_area(
    "Enter your comment:",
    value=selected_example
)

# ---------------------------
# Rule-based patterns
# ---------------------------
toxic_phrases = [
    "pathetic", "idiot", "loser", "worthless",
    "you don't deserve", "you're lucky i put up with you",
    "i hate you", "die", "trash", "useless", "get lost"
]

gaslighting_phrases = [
    "you're being crazy", "it's all in your head",
    "overreacting", "you're delirious", "you're imagining things",
    "you're too sensitive"
]

passive_aggressive_phrases = [
    "everything is fine", "sorry if you were offended",
    "for your own good", "i expected better from you"
]

sarcasm_phrases = [
    "yeah right", "big deal", "as if",
    "good job", "wow really", "nice going genius",
    "what a brilliant idea", "good luck with that lol"
]

sarcasm_markers = ["#sarcasm", "/s"]

# ---------------------------
# Prediction
# ---------------------------
if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, max_length=96)

        with torch.no_grad():
            output = model(**inputs)
            probs = F.softmax(output.logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()

        # ---------------------------
        # Model Output
        # ---------------------------
        if pred == 1:
            st.error(f"Toxic Comment (Confidence: {confidence:.2f})")
        else:
            st.success(f"Not Toxic (Confidence: {confidence:.2f})")

        # ---------------------------
        # Rule-based detection
        # ---------------------------
        text_lower = user_input.lower()
        flags = []

        if any(p in text_lower for p in toxic_phrases):
            flags.append("Explicit insult detected")

        if any(p in text_lower for p in gaslighting_phrases):
            flags.append("Gaslighting / manipulation detected")

        if any(p in text_lower for p in passive_aggressive_phrases):
            flags.append("Passive-aggressive tone detected")

        if any(p in text_lower for p in sarcasm_phrases):
            flags.append("Possible sarcasm detected")

        if any(p in text_lower for p in sarcasm_markers):
            flags.append("Sarcasm marker detected")

        # ---------------------------
        # Show flags
        # ---------------------------
        if flags:
            st.subheader("Additional Insights")
            for f in flags:
                st.warning(f)
