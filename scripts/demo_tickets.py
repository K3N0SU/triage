
API_TICKETS = [
    {
        "hours_ago": 30,
        "subject": "Cannot log in after enabling two-factor authentication",
        "body": "Hi,\n\nI turned on 2FA yesterday and now the login page keeps rejecting my one-time codes. "
                "I've synced the clock on my phone and tried the backup codes too. I get the error "
                "\"Invalid verification code\" every time.\n\nI'm on Windows 11 using Chrome 120.\n\nThanks,\nMaya",
        "requester": "maya.lindqvist@example.org",
    },
    {
        "hours_ago": 3,
        "subject": "Charged twice for the annual plan",
        "body": "Hello, my credit card statement shows two charges of $588 on 2 December for the Team annual plan. "
                "We only have one workspace. Please refund the duplicate charge and send a corrected invoice.",
        "requester": "accounts@brightlane.example",
    },
    {
        "hours_ago": 0.5,
        "subject": "Stored XSS in project description field",
        "body": "While testing our workspace I found that the project description renders HTML. Putting "
                "<img src=x onerror=alert(document.cookie)> in the description executes in every member's browser "
                "when they open the project. This looks like a stored XSS vulnerability that could be used for "
                "account takeover. I have not shared this anywhere else. Happy to give more detail.",
        "requester": "researcher@securemail.example",
    },
    {
        "hours_ago": 1.2,
        "subject": "Dashboard down for our whole team - 503 errors",
        "body": "Since about 09:40 UTC nobody in our company can open the dashboard. All users get "
                "\"503 Service Unavailable\" and the status page still says everything is operational. "
                "This is blocking our sprint planning.",
        "requester": "ops@kestrel-labs.example",
    },
    {
        "hours_ago": 20,
        "subject": "Question about upgrading from Starter to Business",
        "body": "We're a team of 45 and are considering moving from Starter to Business. Is there a discount "
                "for annual billing or for nonprofits, and can we keep our existing integrations during the "
                "switch? Could someone from sales give us a quote?",
        "requester": "director@harborfood.example",
    },
    {
        "hours_ago": 50,
        "subject": "Return request for damaged hardware token",
        "body": "The YubiKey bundle we ordered (order #NW-55812) arrived with a cracked casing on two of the "
                "five keys. We'd like an exchange for the two damaged units rather than a refund. Shipping "
                "label please?",
        "requester": "it@ferncliff.example",
    },
    {
        "hours_ago": 5,
        "subject": "API returns 429 Too Many Requests far below documented limit",
        "body": "Our integration polls /v2/tasks every 10 seconds from a single worker, which is well under the "
                "documented 600 requests per minute. Since this morning we get HTTP 429 Too Many Requests after "
                "roughly 40 calls. Header X-RateLimit-Remaining shows 0 even on the first call after a pause.\n\n"
                "SDK version 3.8.2, Python 3.12 on Ubuntu 22.04.",
        "requester": "dev@pinegrove.example",
    },
    {
        "hours_ago": 70,
        "subject": "How do I change the default time zone for new projects?",
        "body": "Hi there, small question: new projects always use UTC. Where can I set our workspace default "
                "to Europe/Berlin? Thank you!",
        "requester": "lena@studio-acht.example",
    },
    {
        "hours_ago": 8,
        "subject": "This is the third time I report this and nothing happens",
        "body": "Your mobile app crashes EVERY time I open a task with attachments. I reported this two weeks "
                "ago and again last week and nobody answered. This is unacceptable for a paid product. "
                "iPhone 15, iOS 17.2, app version 5.4.0.",
        "requester": "j.moreau@example.fr",
    },
    {
        "hours_ago": 26,
        "subject": "Parental leave policy for contractors",
        "body": "Hello HR, I'm a contractor on the platform team. Does the parental leave policy apply to "
                "contractors as well, and who should I talk to about scheduling it from March?",
        "requester": "a.kowalski@northwind.example",
    },
    {
        "hours_ago": 4,
        "subject": "VPN disconnects every 10 minutes since the client update",
        "body": "Since the GlobalProtect client was updated to 6.1.3 on my laptop the VPN drops every ten minutes "
                "and I have to sign in again. Colleagues on the older version don't see it. Windows 10, "
                "ThinkPad T14.",
        "requester": "r.ahmed@northwind.example",
    },
    {
        "hours_ago": 2,
        "subject": "Export to CSV produces an empty file",
        "body": "Exporting the Q4 roadmap board to CSV downloads a file with only the header row. Smaller boards "
                "export fine. The board has about 3,000 cards.\n\nSteps to reproduce:\n1. Open the Q4 roadmap board\n"
                "2. Click Export > CSV\n3. Open the downloaded file\n\nExpected: all cards. Actual: header only.",
        "requester": "pm@tidewater.example",
    },
    {
        "hours_ago": 0.2,
        "subject": "Cannot log in after enabling two-factor authentication",
        "body": "Hi,\n\nI turned on 2FA yesterday and now the login page keeps rejecting my one time codes. "
                "I synced the clock on my phone and tried the backup codes too, still \"Invalid verification code\".\n\n"
                "Windows 11, Chrome.\n\nMaya",
        "requester": "maya.lindqvist@example.org",
    },
    {
        "hours_ago": 12,
        "subject": "Need invoice address changed",
        "body": "Please update the billing address on our invoices to: Lagerstrasse 12, 8004 Zurich. "
                "Future invoices should also show our VAT number CHE-123.456.789.",
        "requester": "finance@alpenrose.example",
    },
    {
        "hours_ago": 9,
        "subject": "Scheduled maintenance window clashes with our go-live",
        "body": "Your maintenance announced for Saturday 02:00-04:00 UTC overlaps with our production go-live. "
                "Will the API be fully unavailable during that window or just degraded? We need to plan around it.",
        "requester": "cto@quayside.example",
    },
    {
        "hours_ago": 40,
        "subject": "Feature idea: recurring tasks",
        "body": "It would be great to have tasks that repeat every week, like our Monday reporting checklist. "
                "Right now we copy the task manually each week.",
        "requester": "ops@littlebird.example",
    },
    {
        "hours_ago": 0.9,
        "subject": "Dashboard für das ganze Team nicht erreichbar (Fehler 503)",
        "body": "Hallo,\n\nseit heute Morgen bekommen alle Kolleginnen und Kollegen beim Öffnen des Dashboards die "
                "Meldung \"503 Service Unavailable\". Die mobile App funktioniert noch. Bitte um schnelle Rückmeldung.\n\n"
                "Viele Grüße\nJonas Brandt",
        "requester": "jonas.brandt@werkhaus.example",
    },
    {
        "hours_ago": 7,
        "subject": "Rechnung mit falscher Umsatzsteuer-ID",
        "body": "Guten Tag,\n\nauf unserer Rechnung vom Dezember steht noch unsere alte Umsatzsteuer-ID. Bitte stellen "
                "Sie die Rechnung mit der neuen ID DE298765432 neu aus, damit unsere Buchhaltung sie verbuchen kann.\n\n"
                "Mit freundlichen Grüßen\nSabine Krüger",
        "requester": "buchhaltung@werkhaus.example",
    },
]

EMAILS = [
    {
        "hours_ago": 6,
        "raw": """From: Daniel Osei <daniel.osei@meridian-health.example>
To: support@northwind.example
Subject: Sync between desktop app and web stopped working
Message-ID: <CAF8x1@mail.meridian-health.example>
Date: Fri, 12 Dec 2026 09:14:00 +0000
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary="b1"

--b1
Content-Type: text/plain; charset="utf-8"

Hello,

Changes I make in the desktop app (version 4.2.1 on macOS 14.2) no longer show up on the web.
The sync icon spins forever and the log shows:

SyncError: conflict on revision 8812, remote is ahead

Restarting the app did not help.

Best regards,
Daniel Osei
IT Coordinator, Meridian Health
+44 20 7946 0000

--b1
Content-Type: text/html; charset="utf-8"

<p>Hello,</p><p>Changes I make in the desktop app no longer show up on the web.</p>
--b1--
""",
    },
    {
        "hours_ago": 1,
        "raw": """From: "Kestrel Labs Ops" <ops2@kestrel-labs.example>
To: support@northwind.example
Subject: URGENT dashboard down for all users - 503
Message-ID: <k2-778@kestrel-labs.example>
Content-Type: text/plain; charset="utf-8"

Since 09:40 UTC nobody in our company can open the dashboard. All users get
"503 Service Unavailable" and the status page still says operational.
This is blocking sprint planning, please escalate.

Sent from my iPhone
""",
    },
    {
        "hours_ago": 15,
        "raw": """From: Priya Natarajan <priya@larkspur.example>
To: billing@northwind.example
Subject: Re: Your invoice NW-2026-1187
Message-ID: <reply-9921@larkspur.example>
In-Reply-To: <inv-1187@northwind.example>
Content-Type: text/plain; charset="utf-8"

Hi,

The invoice lists 32 seats but we reduced to 25 seats on 1 November. Can you
issue a corrected invoice before we pay?

Thanks,
Priya

On Thu, 11 Dec 2026 at 08:00, Northwind Billing <billing@northwind.example> wrote:
> Dear customer,
> please find attached invoice NW-2026-1187 for December.
> Total due: 1,568.00 USD
""",
    },
    {
        "hours_ago": 18,
        "raw": """From: Tomasz Wrobel <t.wrobel@northwind.example>
To: it-help@northwind.example
Subject: New laptop for onboarding on Monday
Message-ID: <tw-112@northwind.example>
Content-Type: multipart/mixed; boundary="mix"

--mix
Content-Type: text/plain; charset="utf-8"

Hi IT,

We have a new designer starting Monday. Could you prepare a MacBook Pro with
Figma, Slack and access to the design shared drive? Hardware request form attached.

Cheers,
Tomasz

--mix
Content-Type: application/pdf
Content-Disposition: attachment; filename="hardware-request.pdf"
Content-Transfer-Encoding: base64

JVBERi0xLjQKJcfsj6IK
--mix--
""",
    },
]

EMAIL_REPLY = """From: Daniel Osei <daniel.osei@meridian-health.example>
To: support@northwind.example
Subject: Re: Sync between desktop app and web stopped working
Message-ID: <CAF8x2@mail.meridian-health.example>
In-Reply-To: <CAF8x1@mail.meridian-health.example>
References: <CAF8x1@mail.meridian-health.example>
Content-Type: text/plain; charset="utf-8"

Small update: it also happens on a second Mac, so it is not just my machine.

Daniel

On Fri, 12 Dec 2026 at 09:14, Daniel Osei <daniel.osei@meridian-health.example> wrote:
> Changes I make in the desktop app no longer show up on the web.
"""

GITHUB_ISSUES = [
    {
        "hours_ago": 7,
        "number": 1423,
        "title": "Desktop client crashes on startup after 4.3.0 update (NullPointerException)",
        "labels": ["bug", "desktop"],
        "user": "kchen-dev",
        "body": """After updating to 4.3.0 the desktop client closes immediately on startup.

**Environment**
- Northwind Desktop 4.3.0
- Windows 11 23H2
- Java runtime bundled with the app

**Steps to reproduce**
1. Install 4.3.0 over 4.2.1
2. Launch the app
3. App window flashes and closes

**Log**
```
Exception in thread "main" java.lang.NullPointerException: Cannot invoke "Workspace.getId()" because "ws" is null
    at com.northwind.desktop.sync.SyncManager.start(SyncManager.java:142)
    at com.northwind.desktop.App.main(App.java:57)
```
""",
    },
    {
        "hours_ago": 36,
        "number": 1398,
        "title": "Allow filtering the board by custom fields",
        "labels": ["enhancement"],
        "user": "maria-ux",
        "body": "It would help a lot to filter board views by custom field values (e.g. Customer = ACME). "
                "Right now only assignee, label and due date filters exist.",
    },
    {
        "hours_ago": 11,
        "number": 1417,
        "title": "Webhook deliveries retried forever when endpoint returns 410",
        "labels": ["bug", "api"],
        "user": "devon-r",
        "body": """Our old webhook endpoint now returns 410 Gone, but Northwind keeps retrying it every few minutes.
A 410 should disable the subscription.

Python SDK 3.8.2 shows:

Traceback (most recent call last):
  File "/srv/hooks/app.py", line 31, in handle
    verify(payload)
  File "/srv/hooks/verify.py", line 12, in verify
    raise ValueError("unknown subscription")
ValueError: unknown subscription
""",
    },
]

OVERRIDES = [
    {"subject": "Parental leave policy", "team": "Human Resources", "priority": "P3", "category": "Request",
     "note": "HR question, not product"},
    {"subject": "How do I change the default time zone", "team": "Product Support", "priority": "P3",
     "category": "Request", "note": None},
]

RESOLVE = ["Need invoice address changed", "Feature idea: recurring tasks"]
RESPONDED = ["Question about upgrading from Starter to Business"]
