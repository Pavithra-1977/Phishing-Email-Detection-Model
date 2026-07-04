"""
main.py - Entry point for the Phishing Email Detection Model.

Run this script to:
  1. Train the model on a synthetic phishing/legitimate email dataset
  2. View accuracy metrics and confusion matrix
  3. Interactively classify your own emails
"""

import sys
from model import train_model, predict_email

DEMO_EMAILS = [
    {
        "label": "Phishing",
        "text": (
            "URGENT: Your PayPal account has been suspended! "
            "Click http://paypal-secure-verify.xyz/confirm to restore access immediately. "
            "Failure to verify within 24 hours will result in permanent account closure."
        ),
    },
    {
        "label": "Phishing",
        "text": (
            "Congratulations! You've been selected to receive a FREE iPhone 15 Pro. "
            "Claim your prize at http://free-iphone-winner.cc/claim?ref=user12345 "
            "Offer expires tonight — Act NOW!"
        ),
    },
    {
        "label": "Legitimate",
        "text": (
            "Hi Sarah, just a reminder that our team standup is at 10 AM tomorrow. "
            "Please add your updates to the shared doc beforehand. See you then!"
        ),
    },
    {
        "label": "Legitimate",
        "text": (
            "Your Amazon order #114-9284710 has been shipped via UPS. "
            "Estimated delivery: July 7, 2026. You can track your package from your orders page."
        ),
    },
    {
        "label": "Phishing",
        "text": (
            "IRS NOTICE: You have an unclaimed tax refund of $2,847. "
            "Submit your details at http://irs-refund-portal.tk/claim before it expires. "
            "Social Security Number required for verification."
        ),
    },
    {
        "label": "Legitimate",
        "text": (
            "Your pull request #287 'Add user authentication' has been approved by 2 reviewers. "
            "All CI checks passed. You may now merge into main."
        ),
    },
]


def run_demo(clf, extractor):
    """Run predictions on a set of demo emails and display results."""
    print("\n" + "=" * 60)
    print("  DEMO — CLASSIFYING SAMPLE EMAILS")
    print("=" * 60)

    correct = 0
    for i, email in enumerate(DEMO_EMAILS, 1):
        result = predict_email(email["text"], clf=clf, extractor=extractor)
        predicted_label = "Phishing" if result["label"] == 1 else "Legitimate"
        match = "✓" if predicted_label == email["label"] else "✗"
        correct += predicted_label == email["label"]

        print(f"\n[Email {i}]")
        print(f"  Text       : {email['text'][:80]}...")
        print(f"  Expected   : {email['label']}")
        print(f"  Predicted  : {result['class_name']}  (confidence: {result['confidence']:.2%})  {match}")

    print(f"\nDemo accuracy: {correct}/{len(DEMO_EMAILS)} correct")


def interactive_mode(clf, extractor):
    """Allow the user to type emails and get real-time classifications."""
    print("\n" + "=" * 60)
    print("  INTERACTIVE MODE — Type an email to classify it")
    print("  (type 'quit' or 'exit' to stop)")
    print("=" * 60)

    while True:
        print()
        try:
            user_input = input("📧 Enter email text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        if not user_input:
            print("Please enter some text.")
            continue

        result = predict_email(user_input, clf=clf, extractor=extractor)
        print(f"\n  Result     : {result['class_name']}")
        print(f"  Confidence : {result['confidence']:.2%}")

        if result["label"] == 1:
            print("  ⚠️  This email shows signs of phishing. Do NOT click links or share personal info.")
        else:
            print("  ✅ This email appears legitimate.")


def main():
    # Train model
    clf, extractor, acc, roc_auc = train_model()

    # Demo predictions
    run_demo(clf, extractor)

    # Optionally enter interactive mode
    if "--interactive" in sys.argv or "-i" in sys.argv:
        interactive_mode(clf, extractor)
    else:
        print("\n💡 Tip: Run with --interactive (or -i) flag for live email classification.")
        print("   Example: python main.py --interactive\n")


if __name__ == "__main__":
    main()
