"""Test corpus for the multilingual TTS benchmark.

Three tiers per language:
  - `short`  : ~10 words. Used for the latency / TTFA target in the brief (S3.3).
  - `long`   : multi-clause paragraph. Stresses prosody + long-form stability.
  - `hard`   : names, numbers, code-switching. This is where TTS usually breaks.

The Hindi `hard` item is the real NJ E-Wealth utterance that matches the
reference speaker's own domain: heavily code-mixed Hindi/English, which is
exactly the failure mode we want on record rather than hidden.
"""

REFERENCE_TRANSCRIPT = (
    "NJ E-Wealth या NJ E-Wealth MF account में अपना account open करने के लिए पहले "
    "transact पर जाइए, फिर mutual funds, फिर purchase या buy या SIP पर जाकर के आप "
    "वहां से scheme select कर सकते हैं और उसके आगे का process मैं आपको आगे बताती हूँ।"
)

TEXTS = {
    "en": {
        "short": "Please open your account and select a scheme before you continue.",
        "long": (
            "To open your investment account, first go to the transact section, then "
            "choose mutual funds. From there you can select purchase, buy, or start a "
            "systematic investment plan. Once you have picked a scheme, the remaining "
            "steps are straightforward and I will walk you through each one."
        ),
        "hard": (
            "Your folio 27635237 was credited with 45,250 rupees on 13 July 2026, and "
            "Shivangee from NJ E-Wealth will confirm the NAV within 24 hours."
        ),
    },
    "ar": {
        # MSA. Rough gloss: "Please open your account and choose a fund before continuing."
        "short": "من فضلك افتح حسابك واختر صندوق الاستثمار قبل أن تكمل العملية.",
        "long": (
            "لفتح حساب الاستثمار الخاص بك، انتقل أولا إلى قسم المعاملات، ثم اختر "
            "الصناديق المشتركة. بعد ذلك يمكنك اختيار الشراء أو بدء خطة استثمار "
            "منتظمة. وبمجرد اختيار الصندوق المناسب، سأشرح لك بقية الخطوات بالتفصيل."
        ),
        "hard": (
            "تم إيداع مبلغ 45,250 روبية في حسابك رقم 27635237 بتاريخ 13 يوليو 2026، "
            "وسيتم تأكيد صافي قيمة الأصول خلال 24 ساعة."
        ),
    },
    "hi": {
        "short": "कृपया अपना खाता खोलिए और आगे बढ़ने से पहले योजना चुनिए।",
        "long": (
            "अपना निवेश खाता खोलने के लिए सबसे पहले लेनदेन वाले भाग में जाइए, फिर "
            "म्यूचुअल फंड चुनिए। वहाँ से आप खरीद या नियमित निवेश योजना शुरू कर सकते हैं। "
            "योजना चुनने के बाद बाकी की प्रक्रिया मैं आपको विस्तार से समझा दूँगी।"
        ),
        # The real in-domain utterance: code-mixed Hindi/English + product names.
        "hard": REFERENCE_TRANSCRIPT,
    },
}

LANGS = ["en", "ar", "hi"]
TIERS = ["short", "long", "hard"]


def word_count(text: str) -> int:
    return len(text.split())
