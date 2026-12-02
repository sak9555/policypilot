"""Writes a FICTIONAL 'Sample Bank' lending policy (12 documents) into data/docs/ so the project runs and can be evaluated
before you add real documents. Rules, numbers and names are invented for the demo and are NOT real RBI or bank policy."""
import os

DOCS = {
"eligibility": ("Loan Eligibility", {
 "Basic eligibility": "Applicants must be between 21 and 60 years of age at the time the loan matures. Salaried applicants need at least six months in their current job and a net monthly income of Rs 25,000 or more. Self-employed applicants need two years of business vintage and two years of income tax returns.",
 "Repayment capacity": "The total of all monthly EMIs including the new loan must not exceed 50 percent of net monthly income. This fixed obligation to income ratio is checked for every application. Applications above the limit are declined or the borrower is asked to add a co-applicant with income.",
 "Documents required": "Submit salary slips for the last three months, bank statements for six months, a PAN card, an address proof, and Form 16 or the latest income tax return. Self-employed applicants also submit business registration and a profit and loss statement."}),
"kyc": ("Know Your Customer Rules", {
 "Identity and address proof": "A PAN card is mandatory for every borrower. Aadhaar, passport, voter ID and driving licence are accepted as address proof. Documents must be current and the name must match across all papers.",
 "Video KYC": "Verification can be completed through a live video call with a bank officer. The call captures the customer's location and a photo and usually takes about ten minutes. Video KYC is available every day from 9 am to 9 pm.",
 "Periodic KYC update": "Customers must refresh their KYC details periodically. High risk customers update every 2 years, medium risk every 8 years and low risk every 10 years. If the update is missed, transactions can be restricted after a notice is sent."}),
"interest": ("Interest Rates and Fees", {
 "Interest rate types": "A loan carries either a fixed rate that stays constant, or a floating rate linked to an external benchmark. Floating rates reset every three months. The spread over the benchmark is fixed at sanction and cannot be raised later.",
 "APR disclosure": "Before sanction, a Key Fact Statement shows the annual percentage rate. It includes the interest, processing fee, insurance premium and every other charge so the borrower sees the full cost of the loan before signing. No charge may be added that is not in this statement.",
 "Processing and other fees": "A processing fee of up to 2 percent of the sanctioned amount plus taxes is collected upfront. A flat documentation charge also applies. Every fee is listed in the Key Fact Statement and refunded if the bank rejects the application."}),
"charges": ("Late Payment and Other Charges", {
 "Penal charges": "If an EMI is paid late, a penal charge of 2 percent per month is applied only on the overdue amount. The penal charge is never compounded and no extra interest is added on top of it.",
 "EMI bounce charges": "A flat fee of Rs 500 is charged for every instalment that bounces because the auto-debit mandate fails or the account has insufficient balance. The fee is shown on the next statement.",
 "Grace period": "A grace period of three days after the due date is allowed. No penal charge is applied if the payment arrives within the grace period, and it is not reported as overdue."}),
"prepayment": ("Prepayment and Foreclosure", {
 "Floating rate prepayment": "Individual borrowers pay no prepayment charge when they part pay or fully close a floating rate loan. This applies at any time during the tenure.",
 "Fixed rate prepayment": "On fixed rate loans, early closure costs 3 percent of the outstanding principal during the first 12 months and 2 percent afterwards. A part payment must be at least three EMIs.",
 "Foreclosure process": "Request closure through the app or at a branch. The foreclosure statement stays valid for 7 days. A No Dues Certificate is issued within 15 days of closure and the original property documents are returned within 30 days."}),
"collections": ("Collection and Recovery Conduct", {
 "Contact hours and conduct": "Recovery agents may contact borrowers only between 8 am and 7 pm. Abusive language and threats are prohibited. Relatives, neighbours and the employer must not be called unless they are guarantors.",
 "Recovery agent identification": "Every agent carries an authorisation letter and an identity card. The bank sends an SMS naming the agent before the first visit so the borrower can verify that the person is genuine.",
 "Hardship and restructuring": "Borrowers who face job loss or serious illness can ask for restructuring. Options are a longer tenure or a moratorium of up to six months. The request is assessed within 30 days and the account is reported to credit bureaus as restructured."}),
"grievance": ("Complaints and Grievance Redressal", {
 "Filing a complaint": "Complaints can be raised through the app, the helpline, email or any branch. Every complaint is acknowledged within 24 hours with a reference number that can be used to track it.",
 "Escalation levels": "Level 1: the branch or customer care resolves the issue within 7 days. Level 2: the nodal officer responds within 15 days. Level 3: the principal nodal officer decides within 30 days in total. If the customer is still unhappy, the matter can go to the banking ombudsman.",
 "Compensation for delay": "If a correction to a credit bureau record is delayed beyond 30 days, the bank pays compensation of Rs 100 per day of delay to the customer."}),
"bureau": ("Credit Bureau Reporting", {
 "How we report": "Repayment data is sent to the credit bureaus every month. It shows payments made, overdue amounts and account closures.",
 "Disputing an entry": "A customer who finds a wrong entry, such as an incorrect default, raises a dispute in the app with supporting proof. The bank corrects the record within 30 days and informs the customer of the update.",
 "Credit score factors": "A credit score depends on payment history, how much of the available limit is used, the length of credit history, recent credit enquiries and the mix of loans. Paying on time has the largest effect."}),
"digital": ("Digital Lending Rules", {
 "Disbursement and cooling-off": "Loan money goes directly into the borrower's bank account and never through a third party. A cooling-off period of 3 days lets the borrower exit the loan by repaying the principal and proportionate interest, with no penalty.",
 "App permissions": "A lending app may not access the phone's contacts, photos or files. Camera and location can be used only during onboarding and only with the customer's consent.",
 "Data consent and retention": "Consent is taken for each purpose separately. Customer data is stored in India. After closure, data is deleted on request except records the law requires the bank to keep for 5 years."}),
"fraud": ("Fraud and Unauthorised Transactions", {
 "Reporting unauthorised transactions": "Report an unauthorised transaction within 3 days and the customer has zero liability when the fault lies with the bank. Reported in 4 to 7 days, liability is limited to Rs 10,000. After 7 days, liability follows the board approved policy.",
 "Safe practices": "Never share your OTP, PIN or CVV with anyone. The bank never asks for these on a call, SMS or email. Do not click on links from unknown senders.",
 "Blocking cards and accounts": "A lost or stolen card can be blocked in the app or through the 24x7 helpline. The block takes effect immediately and a replacement card is delivered within 7 days."}),
"secured": ("Secured and Unsecured Loans", {
 "Secured and unsecured": "A secured loan is backed by collateral such as property, gold or a vehicle and carries a lower rate. An unsecured loan has no collateral and the decision depends mainly on the credit score and income.",
 "Loan to value ratios": "The loan to value ratio limits how much can be borrowed against the asset. A gold loan can be up to 75 percent of the gold's value. A home loan can be up to 80 to 90 percent of the property value depending on the loan size. A vehicle loan can be up to 85 percent of the on-road price.",
 "Collateral release": "After the final repayment, the original documents are released and the bank's lien is removed within 14 days."}),
"creditcard": ("Credit Card Terms", {
 "Billing cycle": "A statement is generated every month. The interest-free period is up to 50 days if the full amount is paid by the due date. Purchases made earlier in the cycle enjoy a longer interest-free period.",
 "Minimum due and interest": "Paying only the minimum due keeps the card active, but the unpaid balance attracts a finance charge of 3.5 percent per month. Cash withdrawals attract a fee and interest from the day of withdrawal.",
 "Disputed transactions": "A cardholder can dispute a transaction within 60 days of the statement date. The bank starts a chargeback with the merchant and gives a temporary credit while it investigates."}),
}


def write(root="data/docs"):
    os.makedirs(root, exist_ok=True)
    for key, (title, secs) in DOCS.items():
        with open(os.path.join(root, f"{key}.md"), "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n*Sample Bank (fictional) - demo policy, not real bank or RBI rules.*\n\n")
            for s, t in secs.items():
                f.write(f"## {s}\n{t}\n\n")


if __name__ == "__main__":
    write()
    print(f"wrote {len(DOCS)} documents to data/docs")
