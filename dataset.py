"""
dataset.py - Generates and loads a labeled phishing/legitimate email dataset.
"""

import pandas as pd
import random

# Seed for reproducibility
random.seed(42)

PHISHING_TEMPLATES = [
    "URGENT: Your account has been suspended. Click http://secure-login-verify.xyz/account to restore access immediately.",
    "Congratulations! You've won $1,000,000. Claim your prize at http://prize-claim-now.net/winner?id=84729",
    "Dear Customer, verify your PayPal account now: http://paypal-secure-update.tk/verify or it will be closed.",
    "Your Apple ID was used to sign in from an unknown device. Confirm at http://apple-id-alert.ml/confirm",
    "BANK ALERT: Unusual activity detected. Login at http://yourbank-secure.xyz to confirm your identity.",
    "FREE iPhone 14! You are selected. Visit http://free-iphone-offer.cc/claim?ref=user123 to get yours.",
    "Password expiry notice: Reset your password immediately at http://it-support-reset.net/password-reset",
    "Dear user, your Netflix subscription failed. Update payment at http://netflix-billing-update.xyz/pay",
    "IRS TAX REFUND PENDING: Claim $3,240 at http://irs-refund-portal.tk/claim before it expires.",
    "Security Alert: Someone accessed your account. Verify at http://google-security-alert.ml/verify now.",
    "Your Amazon order has an issue. Confirm address at http://amazon-order-update.cc/confirm?id=92847",
    "URGENT: Your email storage is full. Free up space at http://email-storage-fix.xyz/upgrade now.",
    "Lottery win notification: You won €500,000! Collect at http://eu-lottery-winners.net/collect",
    "Dear valued member, update your credit card at http://bank-secure-portal.ml/update to avoid suspension.",
    "Your FedEx package is on hold. Pay $2.99 customs at http://fedex-delivery-update.cc/pay to release.",
    "MICROSOFT ALERT: Your Windows license expired. Renew at http://ms-license-renew.xyz/activate immediately.",
    "ACT NOW: Your account will be deleted in 24hrs. Login at http://account-save-now.tk/login to prevent this.",
    "Verify your identity to receive your $500 gift card: http://gift-reward-verify.net/claim?token=abc123",
    "Your Instagram was compromised. Secure account at http://instagram-security-fix.ml/secure immediately.",
    "PAYCHECK INCOMING: Confirm your bank details at http://hr-payroll-verify.xyz/confirm for direct deposit.",
    "Click here to unsubscribe from all spam: http://unsubscribe-all-spam.cc/remove?email=you@mail.com",
    "Dear account holder, suspicious login detected. Verify at http://secure-account-check.tk/verify ASAP.",
    "You have a pending tax return. Submit details at http://tax-return-now.net/submit to receive $1,879.",
    "URGENT: Your domain expires in 1 day! Renew at http://domain-renewal-alert.xyz/renew to avoid losing it.",
    "Free antivirus detected 5 viruses on your PC! Download fix at http://pc-virus-fix.ml/download now.",
    "Claim your $200 Walmart gift card: http://walmart-reward-claim.cc/gift?id=user99 Expires tonight!",
    "Your account login from Russia detected. Deny access at http://account-location-alert.net/deny now.",
    "Bitcoin wallet update required. Log in at http://bitcoin-wallet-secure.xyz/update to prevent loss.",
    "You've been selected for a $10,000 grant! Apply at http://government-grant-apply.tk/form today.",
    "Dear Customer: Click http://phishing-test-link.ml/verify to confirm your recent transaction of $499.99.",
]

LEGITIMATE_TEMPLATES = [
    "Hi team, please find the meeting agenda for Monday's standup attached. We'll cover sprint goals and blockers.",
    "Hello, your order #47291 has been shipped and will arrive by Thursday. Track it on our website.",
    "Reminder: quarterly performance reviews are scheduled for next week. Please complete your self-assessment.",
    "Good morning! Here are today's top news headlines from your subscribed topics: technology, science, health.",
    "Your monthly bank statement for June 2026 is now available. Log in to view your account summary.",
    "Thanks for contacting support. We've received your ticket #88321 and will respond within 24 hours.",
    "Hi, just a friendly reminder that your library books are due next Friday. Renew online if needed.",
    "Your flight booking confirmation: Flight AA204, departing July 10 at 8:30 AM from JFK to LAX.",
    "Welcome to our newsletter! This month we cover the latest trends in machine learning and AI research.",
    "Project update: The staging deployment completed successfully. All tests passed. Ready for QA review.",
    "Hi there, we noticed you recently purchased running shoes. Here are some related accessories you might like.",
    "Your appointment with Dr. Smith is confirmed for July 8 at 2:00 PM. Reply to reschedule if needed.",
    "Team lunch is planned for Friday at noon. We're going to the Italian place on 5th. Hope to see you!",
    "The quarterly report is ready for review. Please share your comments by end of day Friday.",
    "Your subscription renewal receipt: Premium Plan - $9.99/month. Thank you for being a loyal subscriber.",
    "Congratulations on completing the Python for Data Science course! Your certificate is now available.",
    "Hi, the code review for PR #142 is done. I left some comments on the authentication module. LGTM overall.",
    "Reminder: the company all-hands meeting is this Thursday at 3 PM in the main conference room.",
    "Your weekly summary: You read 3 articles, completed 2 tasks, and had 5 meetings this week.",
    "We've updated our privacy policy effective August 1, 2026. No action required, just keeping you informed.",
    "Your package from Amazon was delivered to your mailbox at 2:34 PM today. Enjoy your purchase!",
    "Thanks for your feedback on our product. We've logged your suggestion for the upcoming feature release.",
    "Hi, just checking in on the project timeline. Are we still on track for the July 15 deadline?",
    "Your GitHub Actions workflow completed successfully. 47 tests passed, 0 failed. Build artifacts uploaded.",
    "Happy 4th of July! The office will be closed today. Normal hours resume tomorrow, July 5.",
    "Your Spotify Wrapped data is ready. You listened to 15,000 minutes of music this year!",
    "The board meeting minutes from June 28 are now published in the shared drive under Admin/Meetings.",
    "Hi, I've attached the invoice for the consulting services rendered in June. Payment due by July 30.",
    "Your LinkedIn connection request was accepted. You now have 342 connections.",
    "New comment on your blog post: 'Great article on neural networks! Very well explained.'",
]


def generate_dataset(n_phishing: int = 500, n_legitimate: int = 500) -> pd.DataFrame:
    """
    Generate a synthetic dataset by augmenting email templates with variations.

    Args:
        n_phishing: Number of phishing samples to generate.
        n_legitimate: Number of legitimate samples to generate.

    Returns:
        Shuffled DataFrame with columns ['text', 'label'].
        label: 1 = Phishing, 0 = Legitimate
    """
    phishing_samples = []
    for _ in range(n_phishing):
        base = random.choice(PHISHING_TEMPLATES)
        # Light augmentation: prepend/append filler phrases
        prefixes = ["", "IMPORTANT: ", "ACTION REQUIRED: ", "Notice: ", "Alert: "]
        suffixes = ["", " Do not ignore.", " Respond immediately.", " Limited time.", " Act fast!"]
        sample = random.choice(prefixes) + base + random.choice(suffixes)
        phishing_samples.append({"text": sample, "label": 1})

    legitimate_samples = []
    for _ in range(n_legitimate):
        base = random.choice(LEGITIMATE_TEMPLATES)
        prefixes = ["", "FYI: ", "Hello, ", "Hi, ", "Dear team, "]
        suffixes = ["", " Let me know if you have questions.", " Thanks!", " Best regards.", ""]
        sample = random.choice(prefixes) + base + random.choice(suffixes)
        legitimate_samples.append({"text": sample, "label": 0})

    df = pd.DataFrame(phishing_samples + legitimate_samples)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    print("\nSample phishing email:")
    print(df[df["label"] == 1]["text"].iloc[0])
    print("\nSample legitimate email:")
    print(df[df["label"] == 0]["text"].iloc[0])
