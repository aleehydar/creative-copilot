"""Generate the sample documents used for demos and evals (our own material, no third-party content).

    python scripts/make_sample_docs.py

NOTE: the brand guide deliberately says NOTHING about discounts. The eval set uses that to check that the
agent admits a gap instead of inventing an answer."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "sample_docs"
OUT.mkdir(exist_ok=True)

RULES_BY_PAGE = [
    [  # page 1
        ("Rule 1. Voice and tone",
         "Write the way a thoughtful friend would talk: warm, honest and plain. Use everyday words and short "
         "sentences. Avoid jargon and hype."),
        ("Rule 2. No superlatives and no guarantees",
         "Do not use words such as best, ever, perfect, guaranteed, number one, miracle or forever. We cannot prove "
         "claims like these and they erode trust. Any claim about results must be specific, true and something we can show."),
        ("Rule 3. No shouting",
         "Never write words in ALL CAPS for emphasis. Use at most one exclamation mark per line of copy, and none in a hook."),
    ],
    [  # page 2
        ("Rule 4. No fear or shame openers",
         "A hook must never open by scaring or shaming the viewer. Avoid openers such as Stop wasting..., "
         "Still doing it the wrong way?, or Warning: your routine is damaging.... Open with something useful, curious or kind."),
        ("Rule 5. Keep hooks short",
         "A hook is the first line spoken or shown in an ad. It must be twelve words or fewer, so that it lands in the "
         "first three seconds of a video or at a glance on an image."),
        ("Rule 6. Never reference competitors",
         "Do not name, mock or compare ourselves with other brands, whether directly or by hints such as big-name "
         "brands or our rivals. Let our own product speak."),
    ],
    [  # page 3
        ("Rule 7. Approved calls to action",
         "Use only one of these calls to action: Shop now, Learn more, Order today, or See how it works. Calls to action "
         "that pressure the viewer, for example Grab yours NOW, Don't miss out or Buy now before it's gone, are not allowed."),
        ("Rule 8. Testimonials",
         "Testimonials must come from real customers who agreed to be featured. Use a first name only. Never script or "
         "reword a customer's words to make them sound stronger."),
        ("Rule 9. No false urgency",
         "Do not invent scarcity or deadlines. Phrases such as Only three left or Last chance may be used only when they "
         "are literally true and can be verified."),
        ("Rule 10. Language",
         "Write in English. Urdu words may be used in Roman script when they feel natural, and never to mislead."),
    ],
]


def build_brand_guide() -> None:
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], spaceBefore=14, spaceAfter=4)
    body = ParagraphStyle("b", parent=styles["BodyText"], leading=15)
    doc = SimpleDocTemplate(str(OUT / "brand_guide.pdf"), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm,
                            topMargin=2.5 * cm, bottomMargin=2.5 * cm, title="Lumiere Brand Voice Guidelines")
    story = [
        Paragraph("Lumiere Home and Care", styles["Title"]),
        Paragraph("Brand voice and advertising guidelines, version 2.1", styles["Heading3"]),
        Paragraph("These guidelines apply to every ad we run, on every channel. They exist so that our advertising "
                  "sounds like us: warm, honest and easy to trust.", body),
        Spacer(1, 6),
    ]
    for i, page in enumerate(RULES_BY_PAGE):
        for title, text in page:
            story += [Paragraph(title, h), Paragraph(text, body)]
        if i < len(RULES_BY_PAGE) - 1:
            story.append(PageBreak())
    story += [Spacer(1, 18), Paragraph("Questions about these guidelines? Contact the brand team.", body)]
    doc.build(story)


BRIEF = """CAMPAIGN BRIEF: WINTER LAUNCH
Owner: Growth team

OBJECTIVE
Introduce the winter range to existing customers and win back lapsed buyers.
Primary goal: purchases. Secondary goal: grow the retargeting audience.

AUDIENCE
Women and men aged 22 to 40 in Karachi, Lahore and Islamabad who bought from us in the last 12 months.

KEY MESSAGES
1. The winter range is soft, warm and made in small batches.
2. Real customers explain why they chose it.
3. Every order ships within three working days.

CREATIVE DIRECTION
Prefer video ads of 15 to 30 seconds. Open on a person, not a product shot.
Test two hooks per concept. Keep the call to action simple.

BUDGET AND TIMING
Test budget is PKR 600,000 over four weeks. Review results every Monday.
Pause any ad that has spent PKR 40,000 with zero purchases.
"""

if __name__ == "__main__":
    build_brand_guide()
    (OUT / "campaign_brief.txt").write_text(BRIEF, encoding="utf-8")
    print("Wrote", OUT / "brand_guide.pdf", "and", OUT / "campaign_brief.txt")
