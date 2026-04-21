from typing import Any

import gradio as gr
import nltk
import numpy as np
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer, pipeline as _hf_pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langdetect import detect_langs

hf_pipeline: Any = _hf_pipeline

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

print("Loading models... this may take a moment on first run.")

hf_tokenizer_bert = AutoTokenizer.from_pretrained("bert-base-uncased")
hf_tokenizer_gpt2 = AutoTokenizer.from_pretrained("gpt2")

sentiment_pipeline_distilbert: Any = hf_pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)
sentiment_pipeline_roberta: Any = hf_pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

similarity_model_minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
similarity_model_paraphrase = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L3-v2")

zero_shot_pipeline_bart: Any = hf_pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)
zero_shot_pipeline_cross: Any = hf_pipeline(
    "zero-shot-classification",
    model="cross-encoder/nli-MiniLM2-L6-H768"
)

ner_pipeline_bert: Any = hf_pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)
ner_pipeline_roberta: Any = hf_pipeline(
    "ner",
    model="Jean-Baptiste/roberta-large-ner-english",
    aggregation_strategy="simple"
)

lang_pipeline_xlmr: Any = hf_pipeline(
    "text-classification",
    model="papluca/xlm-roberta-base-language-detection"
)

summarization_pipeline_bart: Any = hf_pipeline(
    "text2text-generation",
    model="facebook/bart-large-cnn"
)

summarization_pipeline_t5: Any = hf_pipeline(
    "text2text-generation",
    model="google-t5/t5-small"
)

qa_pipeline_distilbert: Any = hf_pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)
qa_pipeline_roberta: Any = hf_pipeline(
    "question-answering",
    model="deepset/roberta-base-squad2"
)

print("All models loaded successfully!")


def tokenize_text(text: str):
    if not text.strip():
        return "No input provided.", "0", "No input provided.", "0", "No input provided.", "0"

    nltk_tokens  = word_tokenize(text)
    nltk_display = " | ".join(nltk_tokens)
    nltk_count   = str(len(nltk_tokens))

    bert_tokens  = hf_tokenizer_bert.tokenize(text)
    bert_display = " | ".join(bert_tokens)
    bert_count   = str(len(bert_tokens))

    gpt2_tokens  = hf_tokenizer_gpt2.tokenize(text)
    gpt2_display = " | ".join(gpt2_tokens)
    gpt2_count   = str(len(gpt2_tokens))

    return nltk_display, nltk_count, bert_display, bert_count, gpt2_display, gpt2_count


def analyze_sentiment(text: str) -> str:
    if not text.strip():
        return "No input provided."

    def format_results(results, title):
        lines = [title, "─" * 40]
        for item in sorted(results, key=lambda x: x["score"], reverse=True):
            label   = item["label"].upper()
            score   = item["score"] * 100
            bar_len = int(score / 5)
            bar     = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(f"  {label:<20} {bar}  {score:.1f}%")
        top = max(results, key=lambda x: x["score"])
        lines.append(f"\n  Verdict: {top['label'].upper()}  —  {top['score']*100:.1f}% confidence")
        return "\n".join(lines)

    results_distilbert = sentiment_pipeline_distilbert(text, top_k=None)
    results_roberta    = sentiment_pipeline_roberta(text, top_k=None)

    block1 = format_results(results_distilbert, "Model 1 — DistilBERT (SST-2)")
    block2 = format_results(results_roberta,    "Model 2 — RoBERTa (Twitter)")

    return block1 + "\n\n" + block2


def compute_similarity(text1: str, text2: str) -> str:
    if not text1.strip() or not text2.strip():
        return "Please provide both texts."

    def score_pair(model):
        emb   = model.encode([text1, text2])
        return float(cosine_similarity(np.array([emb[0]]), np.array([emb[1]]))[0][0])

    def interpret(score):
        if score >= 0.90:
            return "Near Identical — the texts mean almost the same thing."
        elif score >= 0.70:
            return "Highly Similar — strong semantic overlap."
        elif score >= 0.50:
            return "Moderately Similar — some shared meaning."
        elif score >= 0.25:
            return "Weakly Similar — loosely related topics."
        else:
            return "Not Similar — the texts are semantically unrelated."

    def format_block(title, score):
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        return "\n".join([
            title, "─" * 40,
            f"  Text 1: {text1[:60]}{'...' if len(text1) > 60 else ''}",
            f"  Text 2: {text2[:60]}{'...' if len(text2) > 60 else ''}",
            "",
            f"  Score:  {bar}  {score:.4f} / 1.0000",
            f"  {interpret(score)}"
        ])

    score1 = score_pair(similarity_model_minilm)
    score2 = score_pair(similarity_model_paraphrase)

    block1 = format_block("Model 1 — all-MiniLM-L6-v2", score1)
    block2 = format_block("Model 2 — paraphrase-MiniLM-L3-v2", score2)

    return block1 + "\n\n" + block2


def classify_zero_shot(text: str, labels_input: str) -> str:
    if not text.strip():
        return "Please provide a text to classify."
    if not labels_input.strip():
        return "Please provide at least one category label."

    labels = [l.strip() for l in labels_input.split(",") if l.strip()]
    if not labels:
        return "Please provide valid comma-separated labels."

    def format_block(title, result):
        lines = [title, "─" * 40]
        for label, score in zip(result["labels"], result["scores"]):
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            lines.append(f"  {label:<18} {bar}  {score*100:.1f}%")
        lines.append(f"\n  Best Match: {result['labels'][0]}  —  {result['scores'][0]*100:.1f}%")
        return "\n".join(lines)

    result_bart  = zero_shot_pipeline_bart(text,  candidate_labels=labels)
    result_cross = zero_shot_pipeline_cross(text, candidate_labels=labels)

    block1 = format_block("Model 1 — BART-large-MNLI",          result_bart)
    block2 = format_block("Model 2 — NLI-MiniLM2 (Cross-Encoder)", result_cross)

    return block1 + "\n\n" + block2


ENTITY_LABELS = {
    "PER":  "Person",
    "ORG":  "Organisation",
    "LOC":  "Location",
    "MISC": "Miscellaneous",
}

def extract_entities(text: str) -> str:
    if not text.strip():
        return "No input provided."

    def format_block(title, entities):
        if not entities:
            return title + "\n" + "─" * 40 + "\n  No named entities found."
        lines = [title, "─" * 40]
        grouped: dict = {}
        for ent in entities:
            label = ENTITY_LABELS.get(ent["entity_group"], ent["entity_group"])
            grouped.setdefault(label, []).append(f"{ent['word']}  ({ent['score']*100:.1f}%)")
        for label, items in grouped.items():
            lines.append(f"\n  [{label}]")
            for item in items:
                lines.append(f"    - {item}")
        lines.append(f"\n  Total entities found: {len(entities)}")
        return "\n".join(lines)

    entities_bert   = ner_pipeline_bert(text)
    entities_roberta = ner_pipeline_roberta(text)

    block1 = format_block("Model 1 — BERT-base-NER",          entities_bert)
    block2 = format_block("Model 2 — RoBERTa-large-NER",      entities_roberta)

    return block1 + "\n\n" + block2


LANGUAGE_NAMES = {
    "en": "English",    "fr": "French",     "de": "German",   "es": "Spanish",
    "it": "Italian",    "pt": "Portuguese", "nl": "Dutch",    "ru": "Russian",
    "zh-cn": "Chinese (Simplified)",        "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",   "ko": "Korean",     "ar": "Arabic",   "hi": "Hindi",
    "tr": "Turkish",    "pl": "Polish",     "sv": "Swedish",  "da": "Danish",
    "no": "Norwegian",  "fi": "Finnish",
}

XLMR_LANG_NAMES = {
    "ar": "Arabic",    "bg": "Bulgarian",  "de": "German",   "el": "Greek",
    "en": "English",   "es": "Spanish",    "fr": "French",   "hi": "Hindi",
    "it": "Italian",   "ja": "Japanese",   "nl": "Dutch",    "pl": "Polish",
    "pt": "Portuguese","ru": "Russian",    "sw": "Swahili",  "th": "Thai",
    "tr": "Turkish",   "ur": "Urdu",       "vi": "Vietnamese","zh": "Chinese",
}

def detect_language(text: str) -> str:
    if not text.strip():
        return "Please provide some text."
    if len(text.strip()) < 10:
        return "Text too short for reliable detection. Please enter at least 10 characters."

    lines = []

    try:
        detected = detect_langs(text)
        lines.append("Model 1 — langdetect (statistical)")
        lines.append("─" * 40)
        primary_code = str(detected[0].lang)
        primary_name = LANGUAGE_NAMES.get(primary_code, primary_code.upper())
        lines.append(f"  Detected: {primary_name} ({primary_code})")
        lines.append("")
        lines.append("  All Probabilities:")
        for lang_obj in detected:
            code    = str(lang_obj.lang)
            name    = LANGUAGE_NAMES.get(code, code.upper())
            prob    = lang_obj.prob
            bar     = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
            lines.append(f"    {name:<25} {bar}  {prob*100:.1f}%")
        lines.append(f"\n  Confidence: {detected[0].prob*100:.1f}%")
    except Exception as e:
        lines.append(f"  langdetect error: {str(e)}")

    lines.append("")

    try:
        xlmr_results = lang_pipeline_xlmr(text, top_k=5)
        lines.append("Model 2 — XLM-RoBERTa (papluca)")
        lines.append("─" * 40)
        top = xlmr_results[0]
        top_name = XLMR_LANG_NAMES.get(top["label"], top["label"].upper())
        lines.append(f"  Detected: {top_name} ({top['label']})")
        lines.append("")
        lines.append("  Top Probabilities:")
        for item in xlmr_results:
            code  = item["label"]
            name  = XLMR_LANG_NAMES.get(code, code.upper())
            score = item["score"] * 100
            bar   = "█" * int(item["score"] * 20) + "░" * (20 - int(item["score"] * 20))
            lines.append(f"    {name:<25} {bar}  {score:.1f}%")
        lines.append(f"\n  Confidence: {top['score']*100:.1f}%")
    except Exception as e:
        lines.append(f"  XLM-RoBERTa error: {str(e)}")

    return "\n".join(lines)


def summarize_text(text: str) -> str:
    if not text.strip():
        return "Please provide some text to summarize."
    if len(text.split()) < 30:
        return "Text too short to summarize. Please provide at least 30 words."

    def format_block(title, pipeline, input_text, min_len, max_len):
        try:
            result = pipeline(
                        input_text,
                        max_new_tokens=max_len,
                        do_sample=False
                    )
            summary = result[0]["generated_text"]
            original_words = len(text.split())
            summary_words  = len(summary.split())
            compression    = (1 - summary_words / original_words) * 100
            return "\n".join([
                title,
                "─" * 40,
                f"  Original length : {original_words} words",
                f"  Summary length  : {summary_words} words",
                f"  Compression     : {compression:.1f}% reduction",
                "",
                "  Summary:",
                f"  {summary}"
            ])
        except Exception as e:
            return f"{title}\n" + "─" * 40 + f"\n  Error: {str(e)}"

    block1 = format_block("Model 1 — BART-large-CNN (Facebook)", summarization_pipeline_bart, text,              30, 130)
    block2 = format_block("Model 2 — T5-small (Google)",         summarization_pipeline_t5,   "summarize: " + text, 20,  80)

    return block1 + "\n\n" + block2


def answer_question(context: str, question: str) -> str:
    if not context.strip():
        return "Please provide a context paragraph."
    if not question.strip():
        return "Please provide a question."

    def format_block(title, pipeline):
        try:
            result = pipeline(question=question, context=context)
            answer     = result["answer"]
            confidence = result["score"] * 100
            bar        = "█" * int(confidence / 5) + "░" * (20 - int(confidence / 5))
            return "\n".join([
                title,
                "─" * 40,
                f"  Answer     : {answer}",
                f"  Confidence : {bar}  {confidence:.1f}%",
            ])
        except Exception as e:
            return f"{title}\n" + "─" * 40 + f"\n  Error: {str(e)}"

    block1 = format_block("Model 1 — DistilBERT (SQuAD)",    qa_pipeline_distilbert)
    block2 = format_block("Model 2 — RoBERTa-base (SQuAD2)", qa_pipeline_roberta)

    return block1 + "\n\n" + block2


with gr.Blocks(
    title="NLP Toolkit",
    theme=gr.themes.Glass(primary_hue="gray", secondary_hue="slate"),  # type: ignore[attr-defined]
    css="""
        .tab-label { font-size: 15px; font-weight: 600; }
        .output-box textarea { font-family: monospace; font-size: 13px; }
        footer { display: none !important; }
    """
) as app:

    gr.Markdown("""
    # NLP Toolkit
    An integrated Natural Language Processing application. Each tab compares two models side by side.
    """)

    with gr.Tab("Tokenization"):
        gr.Markdown("### Tab 1: Text Preprocessing — Tokenization\nCompare how **NLTK (word-level)**, **BERT (WordPiece)**, and **GPT-2 (BPE)** tokenizers split the same text.")
        with gr.Row():
            tok_input = gr.Textbox(
                label="Input Text",
                value="Artificial intelligence is transforming the world at an unprecedented pace!",
                lines=3,
                placeholder="Type your text here..."
            )
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### NLTK — Word-Level")
                nltk_out   = gr.Textbox(label="Tokens (separated by |)", lines=3, elem_classes="output-box")
                nltk_count = gr.Textbox(label="Token Count", max_lines=1)
            with gr.Column():
                gr.Markdown("#### BERT — WordPiece")
                bert_out   = gr.Textbox(label="Tokens (separated by |)", lines=3, elem_classes="output-box")
                bert_count = gr.Textbox(label="Token Count", max_lines=1)
            with gr.Column():
                gr.Markdown("#### GPT-2 — Byte-Pair Encoding")
                gpt2_out   = gr.Textbox(label="Tokens (separated by |)", lines=3, elem_classes="output-box")
                gpt2_count = gr.Textbox(label="Token Count", max_lines=1)
        tok_btn = gr.Button("Tokenize", variant="primary")
        tok_btn.click(
            fn=tokenize_text,
            inputs=tok_input,
            outputs=[nltk_out, nltk_count, bert_out, bert_count, gpt2_out, gpt2_count]
        )
        gr.Examples(
            examples=[
                ["The quick brown fox jumps over the lazy dog."],
                ["I'm running the pre-trained transformer model on GPU!"],
                ["ChatGPT is an AI-powered chatbot developed by OpenAI."],
            ],
            inputs=tok_input
        )

    with gr.Tab("Sentiment Analysis"):
        gr.Markdown("### Tab 2: Sentiment Analysis\nCompares **DistilBERT (SST-2)** vs **RoBERTa (Twitter)** — same text, different training data.")
        sent_input = gr.Textbox(
            label="Input Text",
            value="I absolutely loved the movie! The acting was phenomenal and the story was deeply moving.",
            lines=3,
            placeholder="Type your text here..."
        )
        sent_btn = gr.Button("Analyze Sentiment", variant="primary")
        sent_out  = gr.Textbox(label="Results", lines=16, elem_classes="output-box")
        sent_btn.click(fn=analyze_sentiment, inputs=sent_input, outputs=sent_out)
        gr.Examples(
            examples=[
                ["I absolutely loved the movie! The acting was phenomenal."],
                ["This product is terrible. Complete waste of money."],
                ["The weather today is neither good nor bad. Just average."],
                ["I can't believe how amazing this experience has been!"],
            ],
            inputs=sent_input
        )

    with gr.Tab("Semantic Similarity"):
        gr.Markdown("### Tab 3: Semantic Similarity\nCompares **all-MiniLM-L6-v2** vs **paraphrase-MiniLM-L3-v2** — both use cosine similarity.")
        with gr.Row():
            sim_input1 = gr.Textbox(label="Text 1", value="A man is eating a piece of bread.", lines=3, placeholder="Enter first text...")
            sim_input2 = gr.Textbox(label="Text 2", value="A man is eating food.", lines=3, placeholder="Enter second text...")
        sim_btn = gr.Button("Compare Texts", variant="primary")
        sim_out  = gr.Textbox(label="Results", lines=18, elem_classes="output-box")
        sim_btn.click(fn=compute_similarity, inputs=[sim_input1, sim_input2], outputs=sim_out)
        gr.Examples(
            examples=[
                ["A man is eating a piece of bread.", "A man is eating food."],
                ["The cat sat on the mat.", "The feline rested on the rug."],
                ["I love programming in Python.", "Football is my favorite sport."],
                ["Climate change is an urgent global issue.", "Global warming threatens the planet."],
            ],
            inputs=[sim_input1, sim_input2]
        )

    with gr.Tab("Zero-Shot Classification"):
        gr.Markdown("### Tab 4: Zero-Shot Topic Classification\nCompares **BART-large-MNLI** vs **NLI-MiniLM2 (Cross-Encoder)** — no task-specific training needed.")
        zs_input  = gr.Textbox(
            label="Input Text",
            value="NASA just announced a new mission to Mars, planning to land astronauts by 2040.",
            lines=3,
            placeholder="Type your text here..."
        )
        zs_labels = gr.Textbox(
            label="Categories (comma-separated)",
            value="Politics, Technology, Sports, Science, Entertainment, Health",
            lines=1,
            placeholder="e.g., Politics, Tech, Sports, Science"
        )
        zs_btn = gr.Button("Classify", variant="primary")
        zs_out  = gr.Textbox(label="Results", lines=20, elem_classes="output-box")
        zs_btn.click(fn=classify_zero_shot, inputs=[zs_input, zs_labels], outputs=zs_out)
        gr.Examples(
            examples=[
                ["NASA just announced a new Mars mission.", "Politics, Technology, Sports, Science, Entertainment"],
                ["The president signed a new economic reform bill today.", "Politics, Technology, Sports, Science, Entertainment"],
                ["The team won the championship after a thrilling final.", "Politics, Technology, Sports, Science, Entertainment"],
                ["New AI model beats human performance on medical diagnosis.", "Politics, Technology, Sports, Science, Health"],
            ],
            inputs=[zs_input, zs_labels]
        )

    with gr.Tab("Named Entity Recognition"):
        gr.Markdown("### Tab 5: Named Entity Recognition\nCompares **BERT-base-NER** vs **RoBERTa-large-NER** — both extract people, places, and organisations.")
        ner_input = gr.Textbox(
            label="Input Text",
            value="Apple was founded by Steve Jobs and Steve Wozniak in Cupertino, California in 1976.",
            lines=3,
            placeholder="Enter a sentence with names, places, or organisations..."
        )
        ner_btn = gr.Button("Extract Entities", variant="primary")
        ner_out  = gr.Textbox(label="Results", lines=20, elem_classes="output-box")
        ner_btn.click(fn=extract_entities, inputs=ner_input, outputs=ner_out)
        gr.Examples(
            examples=[
                ["Apple was founded by Steve Jobs and Steve Wozniak in Cupertino, California in 1976."],
                ["Emmanuel Macron met Ursula von der Leyen at the European Parliament in Brussels."],
                ["The Amazon River flows through Brazil, Peru, and Colombia before reaching the Atlantic Ocean."],
                ["NASA's James Webb Space Telescope was launched on December 25, 2021 from French Guiana."],
            ],
            inputs=ner_input
        )

    with gr.Tab("Language Detection"):
        gr.Markdown("### Tab 6: Language Detection\nCompares **langdetect** (statistical) vs **XLM-RoBERTa** (transformer-based).")
        lang_input = gr.Textbox(
            label="Input Text",
            value="L'intelligence artificielle transforme le monde à une vitesse sans précédent.",
            lines=3,
            placeholder="Type text in any language..."
        )
        lang_btn = gr.Button("Detect Language", variant="primary")
        lang_out  = gr.Textbox(label="Results", lines=18, elem_classes="output-box")
        lang_btn.click(fn=detect_language, inputs=lang_input, outputs=lang_out)
        gr.Examples(
            examples=[
                ["L'intelligence artificielle transforme le monde."],
                ["Die Künstliche Intelligenz verändert die Welt."],
                ["La inteligencia artificial está cambiando el mundo."],
                ["Artificial intelligence is transforming the world."],
                ["L'intelligenza artificiale sta trasformando il mondo."],
                ["人工知能は世界を変えつつあります。"],
            ],
            inputs=lang_input
        )

    with gr.Tab("Summarization"):
        gr.Markdown("### Tab 7: Summarization\nCompares **BART-large-CNN** (Facebook) vs **T5-small** (Google) — condenses long text into a short summary.")
        sum_input = gr.Textbox(
            label="Input Text (min. 30 words)",
            value="Artificial intelligence is rapidly transforming industries across the globe. From healthcare to finance, AI-powered systems are automating complex tasks, improving decision-making accuracy, and enabling new capabilities that were previously impossible. Machine learning models trained on vast datasets can now diagnose diseases, predict market trends, translate languages in real time, and generate human-like text. However, this rapid advancement also raises important ethical concerns around bias, privacy, job displacement, and accountability. Governments and organisations worldwide are working to establish frameworks that ensure AI is developed and deployed responsibly, transparently, and in a way that benefits all of society.",
            lines=6,
            placeholder="Paste a long paragraph here (at least 30 words)..."
        )
        sum_btn = gr.Button("Summarize", variant="primary")
        sum_out  = gr.Textbox(label="Results", lines=18, elem_classes="output-box")
        sum_btn.click(fn=summarize_text, inputs=sum_input, outputs=sum_out)
        gr.Examples(
            examples=[
                ["Artificial intelligence is rapidly transforming industries across the globe. From healthcare to finance, AI-powered systems are automating complex tasks, improving decision-making accuracy, and enabling new capabilities that were previously impossible. Machine learning models trained on vast datasets can now diagnose diseases, predict market trends, translate languages in real time, and generate human-like text. However, this rapid advancement also raises important ethical concerns around bias, privacy, job displacement, and accountability."],
                ["The European Union has approved a landmark agreement to regulate artificial intelligence, making it the first major jurisdiction in the world to introduce comprehensive AI legislation. The new rules establish a risk-based framework that categorises AI applications by their potential harm. High-risk systems such as those used in hiring, credit scoring, and law enforcement will be subject to strict requirements around transparency, human oversight, and data quality. Systems deemed unacceptable, such as real-time biometric surveillance in public spaces, will be banned outright."],
                ["Climate change refers to long-term shifts in global temperatures and weather patterns. While some natural factors contribute to these changes, human activities have been the main driver since the 1800s, primarily through the burning of fossil fuels like coal, oil, and gas. This releases greenhouse gases into the atmosphere, trapping heat and causing the planet to warm. The consequences include rising sea levels, more frequent and severe weather events, loss of biodiversity, and disruptions to agriculture and water supplies."],
            ],
            inputs=sum_input
        )

    with gr.Tab("Question Answering"):
        gr.Markdown("### Tab 8: Question Answering\nCompares **DistilBERT (SQuAD)** vs **RoBERTa-base (SQuAD2)** — both extract the answer from the provided context.")
        with gr.Row():
            qa_context = gr.Textbox(
                label="Context",
                value="The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars in Paris, France. It was constructed between 1887 and 1889 as the centerpiece of the 1889 World's Fair. The tower was designed by engineer Gustave Eiffel and stands 330 metres tall. It is the most visited paid monument in the world, attracting millions of tourists every year.",
                lines=6,
                placeholder="Paste a paragraph that contains the answer..."
            )
            qa_question = gr.Textbox(
                label="Question",
                value="Who designed the Eiffel Tower?",
                lines=6,
                placeholder="Ask a question based on the context..."
            )
        qa_btn = gr.Button("Find Answer", variant="primary")
        qa_out  = gr.Textbox(label="Results", lines=12, elem_classes="output-box")
        qa_btn.click(fn=answer_question, inputs=[qa_context, qa_question], outputs=qa_out)
        gr.Examples(
            examples=[
                [
                    "The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars in Paris, France. It was constructed between 1887 and 1889 as the centerpiece of the 1889 World's Fair. The tower was designed by engineer Gustave Eiffel and stands 330 metres tall.",
                    "How tall is the Eiffel Tower?"
                ],
                [
                    "Python is a high-level, general-purpose programming language created by Guido van Rossum and first released in 1991. It emphasises code readability and simplicity. Python supports multiple programming paradigms including procedural, object-oriented, and functional programming.",
                    "Who created Python?"
                ],
                [
                    "The Amazon rainforest covers over 5.5 million square kilometres and spans nine countries in South America. It produces approximately 20 percent of the world's oxygen and is home to around 10 percent of all species on Earth. Deforestation threatens this critical ecosystem.",
                    "How many countries does the Amazon rainforest span?"
                ],
            ],
            inputs=[qa_context, qa_question]
        )


if __name__ == "__main__":
    app.launch()