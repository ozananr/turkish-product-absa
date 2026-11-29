import os
import sys
from pathlib import Path

# `python app.py` ile paket kurulu olmasa da src/ altından import edebilmek için.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from absa.inference import ModelNotFoundError, is_truncated, load, predict  # noqa: E402
from absa.schema import ASPECT_DISPLAY, LABEL_DISPLAY, NO_MENTION  # noqa: E402

EXAMPLES = [
    ["Ürünün malzemesi çok kaliteli ama fiyatı biraz yüksek."],
    ["Kargo hızlı geldi fakat kutusu ezilmişti. Satıcı sorunumu hemen çözdü."],
    ["Telefonun tasarımı çok şık ama şarjı çabuk bitiyor."],
    ["Kumaşı güzel fakat bedeni küçük geldi. Fiyatı ise normal."],
]

HEADERS = ["Özellik", "Duygu", "Güven"]

TITLE = "# Türkçe Ürün Yorumlarında Özellik Bazlı Duygu Analizi"

MOCK_NOTE = "\n_Şu an **sahte model** çalışıyor; sonuçlar gerçek tahmin değildir._"

TRUNCATION_NOTICE = "⚠️ Yorumunuz çok uzun olduğu için yalnızca ilk kısmı değerlendirildi."

MOCK_TRUNCATION_NOTICE = (
    "⚠️ Yorumunuz tahmini token sınırını aşıyor. Gerçek modelde yalnızca ilk kısmı değerlendirilir."
)


def analyze(text: str):
    if not isinstance(text, str) or not text.strip():
        gr.Warning("Lütfen analiz etmek için bir yorum yazın.")
        return pd.DataFrame(columns=HEADERS), "", ""

    try:
        result = predict(text)
        truncated = is_truncated(text)

    except (ValueError, TypeError):
        gr.Warning("Yorum analiz edilemedi.")
        return pd.DataFrame(columns=HEADERS), "", ""

    rows = [
        [
            ASPECT_DISPLAY[aspect],
            LABEL_DISPLAY[r["label"]],
            f"{r['confidence']:.0%}",
        ]
        for aspect, r in result.items()
        if r["label"] != NO_MENTION
    ]

    hidden = [
        (f"{ASPECT_DISPLAY[aspect]} — {LABEL_DISPLAY[r['label']]} (%{r['confidence'] * 100:.0f})")
        for aspect, r in result.items()
        if r["label"] == NO_MENTION
    ]

    hidden_text = "\n\n".join(hidden) if hidden else "Yok"

    notice = ""

    if truncated:
        if os.environ.get("ABSA_BACKEND", "").lower() == "mock":
            notice = MOCK_TRUNCATION_NOTICE
        else:
            notice = TRUNCATION_NOTICE

    return pd.DataFrame(rows, columns=HEADERS), hidden_text, notice


def build_demo(backend: str):
    with gr.Blocks(title="Özellik Bazlı Duygu Analizi") as demo:
        gr.Markdown(TITLE + (MOCK_NOTE if backend == "mock" else ""))

        gr.Markdown(
            """
            Sistem, Türkçe ürün yorumlarını 7 özellik üzerinden analiz eder.

            **Kalite / Dayanıklılık:** Malzeme ve üretim kalitesi.
            **Fiyat:** Ürünün fiyatı ve ekonomik değeri.
            **Kargo / Paketleme:** Teslimat ve ambalaj durumu.
            **Satıcı / Hizmet:** Satıcı iletişimi ve müşteri hizmetleri.
            **İşlev / Performans:** Ürünün çalışma başarısı.
            **Görünüm / Tasarım:** Estetik ve fiziksel görünüm.
            **Beden / Uyum:** Ölçü, beden ve kullanım uyumu.

            **Duygu etiketleri:** Olumlu, Olumsuz, Nötr ve Yok.

            Nötr, özellikten bahsedildiğini ancak belirgin bir duygu
            bulunmadığını; Yok ise özellikten bahsedilmediğini ifade eder.

            **Güven skoru**, modelin tahminine ilişkin göreceli
            eminliğini gösterir. Tahminin doğru olduğunu garanti etmez.
            """
        )

        review = gr.Textbox(
            label="Yorum",
            lines=4,
            placeholder="Ürün yorumunu buraya yazın...",
        )

        button = gr.Button("Analiz et", variant="primary")

        notice_box = gr.Markdown()

        table = gr.Dataframe(
            headers=HEADERS,
            interactive=False,
            label="Sonuç",
        )

        with gr.Accordion("Bahsedilmeyen özellikler (yok)", open=False):
            hidden_box = gr.Markdown()

        outputs = [table, hidden_box, notice_box]

        gr.Examples(
            examples=EXAMPLES,
            inputs=review,
            outputs=outputs,
            fn=analyze,
            run_on_click=True,
            cache_examples=False,
        )

        button.click(analyze, inputs=review, outputs=outputs)
        review.submit(analyze, inputs=review, outputs=outputs)

    return demo


if __name__ == "__main__":
    try:
        backend = load()
    except ModelNotFoundError as err:
        sys.exit(str(err))

    demo = build_demo(backend)
    demo.launch(inbrowser=True)
