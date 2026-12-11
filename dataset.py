"""Curated dataset of legitimate and fraudulent job/internship postings for HireShield AI."""

import os
import pandas as pd


def build_training_samples():
    """Return a balanced list of labeled job and internship records (label: 1=fraud, 0=legit)."""
    fraud_samples = [
        # --- Category 1: Registration / Processing / Training Fees ---
        (
            "Software Engineering Intern",
            "TechNova Global Solutions",
            "hr.technova.hiring@gmail.com",
            "",
            "45000 INR/month",
            "Urgent hiring for Software Engineering Interns! Selected candidates will receive Rs 45,000 stipend from home. "
            "No technical interview required, direct selection based on resume. A refundable security deposit and registration "
            "fee of Rs 1,499 is mandatory for onboarding kit and ID card processing. Pay via UPI before 5 PM today.",
            1,
        ),
        (
            "Data Science Internship - Direct Joining",
            "Google Career Partners",
            "google.internships.india@gmail.com",
            "google-careers-apply.blogspot.com",
            "60000 INR/month",
            "Congratulations! You are shortlisted for Google Summer Internship 2026. Work from home 2 hours daily and earn "
            "60000 per month plus free laptop. Candidates must pay Rs 999 certificate verification fee and training fee "
            "immediately to confirm slot. Limited seats available, contact HR on WhatsApp.",
            1,
        ),
        (
            "Campus Ambassador & Junior Developer",
            "Infosys Digital Partner",
            "recruiter.infosys.desk@yahoo.com",
            "",
            "35000 INR/month",
            "Immediate requirement for fresh graduates. Direct offer letter issued within 24 hours without interview. "
            "Pay a nominal processing fee of Rs 750 for background verification and portal activation. Send Aadhaar card "
            "and bank passbook copy to confirm joining.",
            1,
        ),
        (
            "Remote Python Intern",
            "CloudApex Technologies",
            "careers.cloudapex@outlook.com",
            "",
            "$3500/month",
            "Hiring freshers for remote Python development internship. Earn $3500 monthly working part time. Before "
            "receiving your offer letter, candidates are required to purchase our mandatory training module for $49 "
            "refundable after first month salary.",
            1,
        ),
        (
            "Frontend Web Developer Trainee",
            "Microsoft Talent Hub",
            "ms.hiring.team@gmail.com",
            "",
            "50000 INR/month",
            "Guaranteed placement after 15 days virtual internship. Stipend 50,000 INR. Registration charges Rs 1,200 "
            "must be paid online to receive joining kit and official badge. Hurry, only 3 slots left today!",
            1,
        ),
        (
            "Airline Ground Staff & Ticketing Executive",
            "IndiGo Aviation Placement Cell",
            "indigo.jobs.desk@gmail.com",
            "",
            "55000 INR/month",
            "12th pass and graduates can apply for Airport Ground Staff. Salary 55,000 plus accommodation. "
            "No exam, direct interview on phone. Gate pass fee Rs 2,500 and uniform deposit required before joining.",
            1,
        ),
        (
            "Digital Marketing Intern (Paid)",
            "Amazon Affiliate Careers",
            "amazon.hr.recruit99@gmail.com",
            "",
            "40000 INR/month",
            "Work from mobile 1 hour a day and earn 40,000 monthly. Instant selection! Pay Rs 500 registration fee "
            "and share UPI ID for stipend transfer. No resume or prior experience needed.",
            1,
        ),
        (
            "Banking Operations Associate",
            "HDFC Quick Hire Agency",
            "hdfc.placement.support@gmail.com",
            "",
            "48000 INR/month",
            "Urgent opening in banking sector for freshers. Direct joining letter after document verification. "
            "Submit PAN card, Aadhaar, and pay Rs 1,999 refundable interview processing fee today.",
            1,
        ),
        (
            "AI Prompt Engineer Intern",
            "OpenAI Partner Network",
            "hr.openaipartner@proton.me",
            "",
            "$5000/month",
            "Earn $5000 per month training AI models from home! No coding skills required. Mandatory $75 equipment "
            "shipping and onboarding fee via crypto or gift card before laptop dispatch.",
            1,
        ),
        (
            "Software Tester Fresher",
            "TCS Recruitment Portal",
            "tcs.direct.offer@gmail.com",
            "",
            "42000 INR/month",
            "Direct offer letter from TCS HR without technical round. Submit security deposit of Rs 2,000 for laptop "
            "allocation and biometric enrollment. Contact Telegram @tcs_hr_desk immediately.",
            1,
        ),

        # --- Category 2: Unrealistic Salary & Easy Money ---
        (
            "Online Data Entry Operator",
            "FastCash Solutions",
            "fastcash.jobs@gmail.com",
            "",
            "$95/hour",
            "Make $95 per hour typing simple documents from home! Flexible schedule, 100% remote, no experience needed. "
            "Anyone with a smartphone can earn $4000 per week. Weekly payout via PayPal or bank transfer. Apply now!",
            1,
        ),
        (
            "Part-Time Copy Paste Specialist",
            "Global Freelance Hub",
            "global.tasks.hr@yahoo.com",
            "",
            "85000 INR/month",
            "Earn 85,000 INR per month doing simple copy paste work from mobile phone. Only 30 minutes daily work. "
            "No interview, guaranteed weekly income for students and housewives. Message on WhatsApp now.",
            1,
        ),
        (
            "Remote Form Filling Associate",
            "Apex Outsourcing",
            "apex.outsource24@gmail.com",
            "",
            "75000 INR/month",
            "Work from home form filling job with guaranteed Rs 75,000 monthly salary. No target pressure, no skills "
            "required. Just copy text from PDF to portal. Registration fee Rs 600 for login credentials.",
            1,
        ),
        (
            "Social Media Task Reviewer",
            "Pulse Media Agency",
            "pulsemedia.tasks@gmail.com",
            "",
            "3000 INR/day",
            "Earn Rs 3,000 to 5,000 daily just by liking YouTube videos and rating hotel reviews on Google Maps! "
            "Join our Telegram group immediately for daily paid tasks and instant UPI bonus.",
            1,
        ),
        (
            "Junior Executive Assistant (Remote)",
            "Vanguard Wealth Group",
            "hr.vanguard.remote@gmail.com",
            "",
            "$120/hour",
            "Seeking remote executive assistant. Pay is $120/hour for 10 hours a week, no prior experience required. "
            "We will mail you a check to purchase office supplies from our approved vendor.",
            1,
        ),
        (
            "Cryptocurrency Task Analyst",
            "BitEarn Global",
            "bitearn.recruit@mail.ru",
            "",
            "$6000/month",
            "Guaranteed $6,000/month passive salary! Complete simple daily crypto wallet verification tasks. "
            "Deposit $100 starter balance to unlock higher commission tiers and instant withdrawal.",
            1,
        ),
        (
            "Virtual Customer Chat Support",
            "PrimeRemote Staffing",
            "primeremote.jobs@gmail.com",
            "",
            "$85/hour",
            "High paying chat support role at $85 per hour from home! No phone calls, no degree needed. "
            "Immediate start today. Click link and enter bank routing number for direct deposit setup.",
            1,
        ),
        (
            "Student Internship - Content Liking",
            "ViralBoost Marketing",
            "viralboost.intern@gmail.com",
            "",
            "50000 INR/month",
            "College students earn 50,000 monthly working 1 hour daily from hostel! Zero coding or marketing skills needed. "
            "Unlock VIP task package by paying Rs 1,000 initial wallet recharge.",
            1,
        ),
        (
            "Package Reshipping Coordinator",
            "EuroLogistics Express",
            "dispatch@eurologistics-parcel.xyz",
            "",
            "$4800/month",
            "Work from home receiving and forwarding packages! Earn $4,800 per month plus $50 bonus per parcel. "
            "No experience necessary. Must provide SSN and copy of driver license immediately.",
            1,
        ),
        (
            "Typist & Ad Poster",
            "QuickIncome India",
            "quickincome.support@gmail.com",
            "",
            "65000 INR/month",
            "Earn up to 65,000 INR monthly posting simple ads on classified sites from home. Daily payout guaranteed. "
            "100% genuine part-time job. Call or WhatsApp HR manager now.",
            1,
        ),

        # --- Category 3: Sensitive Personal Information / Identity Theft ---
        (
            "Remote Payroll Clerk",
            "NorthStar Enterprise",
            "northstar.payroll.hr@gmail.com",
            "",
            "$45/hour",
            "Selected for Remote Payroll Clerk! To finalize your employee tax profile before the interview, please reply "
            "with your full Social Security Number, bank account number, routing number, and photo of passport.",
            1,
        ),
        (
            "Fresher IT Support Trainee",
            "Wipro Career Desk",
            "wipro.onboarding.hr@gmail.com",
            "",
            "38000 INR/month",
            "Congratulations on selection. Before issuing offer letter, upload clear front and back photos of your "
            "Aadhaar card, PAN card, bank debit card number, and OTP verification code sent to your mobile.",
            1,
        ),
        (
            "Financial Operations Intern",
            "Deloitte Hiring Cell",
            "deloitte.intern.desk@yahoo.com",
            "",
            "45000 INR/month",
            "You are shortlisted for Deloitte Finance Internship. Submit KYC documents including PAN, Aadhaar, "
            "mother maiden name, and net banking verification fee of Rs 500 to activate salary account.",
            1,
        ),
        (
            "Remote Administrative Assistant",
            "Summit Healthcare Corp",
            "summit.hr.careers@outlook.com",
            "",
            "$42/hour",
            "Immediate hire for Remote Admin Assistant. Send us your credit score report, SSN, date of birth, and "
            "online banking login credentials so HR can verify direct deposit eligibility.",
            1,
        ),
        (
            "Software Developer Intern",
            "Accenture Campus Hire",
            "accenture.hr.verify@gmail.com",
            "",
            "40000 INR/month",
            "Urgent campus drive! Share your Aadhaar number, PAN number, bank account details, and CVV or UPI PIN "
            "to complete mandatory stipend mandate registration today.",
            1,
        ),
        (
            "Work From Home Survey Coordinator",
            "Nielsen Global Panel",
            "nielsen.panel.apply@gmail.com",
            "",
            "$55/hour",
            "Earn $55/hr reviewing products from home. To receive your starter check and tablet, send driver license "
            "scan, SSN, and bank account number via email right away.",
            1,
        ),

        # --- Category 4: Fake Recruiter / Messaging-App Only / Spoofed Brand ---
        (
            "Software Engineer - New Grad",
            "Flipkart Careers",
            "flipkart.hiring.official@gmail.com",
            "",
            "18 LPA",
            "Flipkart is hiring 2026 graduates urgently! Interview will be conducted strictly on Telegram chat only. "
            "No video call or coding test. Message @flipkart_hr_bot immediately to receive your joining letter.",
            1,
        ),
        (
            "Cloud Engineer Intern",
            "AWS India Recruitment",
            "aws.recruit.india@hotmail.com",
            "",
            "65000 INR/month",
            "Amazon Web Services is offering paid internships for all branches. Selection via 5-minute WhatsApp text "
            "interview only. Pay Rs 1,500 certification voucher fee to HR account to get offer letter today.",
            1,
        ),
        (
            "UI/UX Design Intern",
            "Adobe Creative Team",
            "adobe.design.interns@gmail.com",
            "",
            "50000 INR/month",
            "Selected directly from LinkedIn! No portfolio review needed. Contact recruiter on WhatsApp +91-9876500000 "
            "within 2 hours or offer will be cancelled. Purchase software license key for Rs 1,800 first.",
            1,
        ),
        (
            "Junior Business Analyst",
            "Meta Platforms Hiring",
            "meta.hr.global@protonmail.com",
            "",
            "$70/hour",
            "Meta is hiring remote business analysts with zero experience! Quick Telegram interview only. "
            "Receive a $3,000 check upfront to buy MacBook Pro from our designated supplier.",
            1,
        ),
        (
            "Cybersecurity Trainee",
            "Cisco Networking Academy HR",
            "cisco.hr.trainee@gmail.com",
            "",
            "45000 INR/month",
            "Guaranteed job after 1-week online bootcamp. Only 2 seats left! Pay Rs 2,499 registration fee today "
            "and send WhatsApp confirmation screenshot to get immediate appointment letter.",
            1,
        ),
        (
            "HR & Talent Intern",
            "Zoho Recruitment",
            "zoho.talent.hire@yahoo.in",
            "",
            "35000 INR/month",
            "Urgent requirement at Zoho. Direct WhatsApp selection, no technical rounds. Deposit Rs 800 for ID badge "
            "and official email creation before orientation tomorrow.",
            1,
        ),

        # --- Category 5: Misleading WFH / MLM / Fake Check / Task Scams ---
        (
            "E-commerce Order Processing Executive",
            "ShopSphere Global",
            "shopsphere.hr@gmail.com",
            "",
            "55000 INR/month",
            "Work from home managing online store orders! Earn commission plus Rs 55,000 fixed salary. "
            "Must prepay for initial sample orders on our merchant portal to unlock higher profit tasks.",
            1,
        ),
        (
            "Hotel Rating & App Optimization Partner",
            "TripAdvisor Remote Desk",
            "tripadvisor.partner99@gmail.com",
            "",
            "$300/day",
            "Flexible remote opportunity! Submit 30 app optimization clicks per day and earn $300 daily in USDT. "
            "Contact trainer on Telegram to get your invitation code and starter deposit link.",
            1,
        ),
        (
            "Independent Brand Representative",
            "Elevate Lifestyle Network",
            "elevate.team.leader@gmail.com",
            "",
            "100000 INR/month",
            "Be your own boss and earn unlimited income up to 1 lakh per month from home! Buy our Rs 4,999 starter "
            "business kit and recruit 5 friends to qualify for monthly bonus payouts.",
            1,
        ),
        (
            "Remote Equipment Setup Coordinator",
            "Apex BioTech Labs",
            "hr@apexbiotech-careers.top",
            "",
            "$65/hour",
            "Congratulations on your remote offer! We are issuing an e-check of $4,200 to deposit into your personal "
            "bank account via mobile deposit and wire $3,500 back to our IT vendor for workstation setup.",
            1,
        ),
        (
            "Mystery Shopper & Gift Card Evaluator",
            "RetailInsights USA",
            "retail.insights.jobs@gmail.com",
            "",
            "$400/assignment",
            "Get paid $400 per assignment evaluating local stores! We will send you a check to buy Apple gift cards "
            "and email us the redemption codes to verify store customer service.",
            1,
        ),
        (
            "Freelance Translator (No Language Test)",
            "LinguaFast Agency",
            "linguafast.projects@gmail.com",
            "",
            "$80/page",
            "Translate simple PDFs at $80 per page using Google Translate! No language degree required. "
            "Pay a refundable $50 membership fee via crypto wallet before receiving your first project.",
            1,
        ),
        (
            "Amazon Product Tester",
            "PrimeReview Club",
            "primereview.vip@gmail.com",
            "",
            "45000 INR/month",
            "Get free electronics and Rs 45,000 monthly testing products from home! Limited spots available today. "
            "Pay Rs 999 shipping insurance fee via UPI to activate your reviewer dashboard.",
            1,
        ),
        (
            "Online Tutor - Guaranteed Stipend",
            "EduSpark Academy",
            "eduspark.hiring@gmail.com",
            "",
            "60000 INR/month",
            "Earn 60,000 per month teaching basic English 1 hour a day. No demo class needed, direct selection! "
            "Pay Rs 1,250 profile verification fee before starting classes.",
            1,
        ),
        # Additional subtle fraud cases to sharpen boundary detection
        (
            "Junior Python Developer (Urgent)",
            "NexaSoft International",
            "nexasoft.recruit@gmail.com",
            "",
            "70000 INR/month",
            "Urgent vacancy for Junior Python Developer. Freshers welcome, zero experience needed. Work from home "
            "flexible hours, high stipend 70,000 INR. Apply immediately via WhatsApp and pay Rs 850 documentation fee.",
            1,
        ),
        (
            "AI Data Labeling Specialist",
            "ScaleWork AI",
            "scalework.ai.jobs@gmail.com",
            "",
            "$75/hour",
            "Work from home labeling images for AI training at $75/hour! Guaranteed acceptance for all applicants. "
            "Complete onboarding by paying a $35 background check fee via PayPal Friends and Family.",
            1,
        ),
        (
            "Remote Travel Booking Agent",
            "SkyLine Holidays",
            "skyline.agent.hr@yahoo.com",
            "",
            "50000 INR/month",
            "Book flight tickets from home and earn Rs 50,000 fixed salary plus incentives. No experience needed. "
            "Portal license fee Rs 2,100 applicable after short telephonic confirmation.",
            1,
        ),
        (
            "Internship - Business Development",
            "GrowthX Ventures",
            "growthx.hr.team@gmail.com",
            "",
            "30000 INR/month",
            "Selected for Business Development Internship! Before joining, every intern must complete a mandatory "
            "paid certification course costing Rs 1,999 from our partner portal. Guaranteed job offer after payment.",
            1,
        ),
        (
            "Back Office Executive",
            "Metro Corporate Services",
            "metrocorp.hiring12@gmail.com",
            "",
            "45000 INR/month",
            "Direct recruitment for Back Office Executive. No interview, immediate joining. Send Aadhaar, PAN, "
            "bank passbook photo, and Rs 1,100 file processing charge to HR WhatsApp number.",
            1,
        ),
        (
            "Mobile App Testing Intern",
            "AppPulse Labs",
            "apppulse.hr@gmail.com",
            "",
            "40000 INR/month",
            "Test mobile apps for 45 minutes daily and earn Rs 40,000 per month! Instant approval on Telegram. "
            "Share bank details and pay Rs 499 account activation fee to unlock tasks.",
            1,
        ),
        (
            "Graduate Engineer Trainee",
            "Larsen & Toubro Direct Desk",
            "lnt.careers.desk@gmail.com",
            "",
            "52000 INR/month",
            "Off-campus direct selection for Graduate Engineer Trainee. No written test! Pay Rs 3,000 refundable "
            "medical and safety kit deposit to receive official joining letter via WhatsApp.",
            1,
        ),
        (
            "Remote Proofreading Intern",
            "WordCraft Publishing",
            "wordcraft.jobs@outlook.com",
            "",
            "$60/hour",
            "Earn $60/hr proofreading short articles from home. No grammar test or interview required. "
            "Send your SSN and $40 security deposit for software access.",
            1,
        ),
        (
            "Digital Sales Coordinator",
            "NovaMart Commerce",
            "novamart.vip.hr@gmail.com",
            "",
            "4000 INR/day",
            "Earn Rs 4,000 daily from home by boosting product ratings on e-commerce platform! Top up merchant "
            "account with Rs 1,000 first to unlock 30% commission orders.",
            1,
        ),
        (
            "Software Intern - Immediate Offer",
            "ByteWave Systems",
            "bytewave.recruiters@gmail.com",
            "",
            "55000 INR/month",
            "Direct internship offer without coding interview! Stipend Rs 55,000/month. Must pay Rs 1,500 "
            "for project allocation and NDA stamp paper fee before Friday.",
            1,
        ),
    ]

    legit_samples = [
        # --- Legitimate Internships & Tech Roles ---
        (
            "Software Engineering Intern (Backend)",
            "Razorpay",
            "campus-hiring@razorpay.com",
            "https://razorpay.com/jobs",
            "45000 INR/month",
            "Razorpay is looking for a Software Engineering Intern to join our Payments Infrastructure team in Bengaluru. "
            "Responsibilities include building scalable REST APIs in Go and Python, writing unit tests, and collaborating "
            "with senior engineers during code reviews. Required: strong data structures, SQL, and Git fundamentals. "
            "Selection process includes an online coding assessment followed by two technical interviews.",
            0,
        ),
        (
            "Machine Learning Intern",
            "Adobe India",
            "university-recruiting@adobe.com",
            "https://careers.adobe.com",
            "50000 INR/month",
            "Join Adobe Research as a Machine Learning Intern for Summer 2026 in Noida or Bengaluru. You will work on "
            "NLP and computer vision models using PyTorch and Python, benchmark model accuracy, and present findings "
            "to the research team. Pursuing B.Tech/M.Tech in Computer Science. Standard technical interview process applies.",
            0,
        ),
        (
            "Frontend Developer Intern",
            "Freshworks",
            "careers@freshworks.com",
            "https://www.freshworks.com/company/careers",
            "30000 INR/month",
            "We are hiring a Frontend Developer Intern in Chennai. You will build accessible UI components in React, "
            "TypeScript, and CSS3, optimize page load performance, and participate in Agile sprint planning. "
            "Applicants should share a GitHub profile or portfolio. No application fee is charged at any stage.",
            0,
        ),
        (
            "Data Analyst Intern",
            "Swiggy",
            "talent@swiggy.in",
            "https://careers.swiggy.com",
            "25000 INR/month",
            "Swiggy is seeking a Data Analyst Intern to support marketplace analytics. Key duties: querying datasets "
            "using SQL, building dashboards in Tableau/Python, and analyzing delivery ETA trends. Must be comfortable "
            "with Pandas, Excel, and statistical hypothesis testing. Interview involves a SQL case study.",
            0,
        ),
        (
            "Full Stack Web Developer",
            "Zoho Corporation",
            "recruit@zohocorp.com",
            "https://www.zoho.com/careers",
            "8 LPA",
            "Zoho Corporation is hiring Full Stack Developers for our Chennai campus. Work on enterprise SaaS products "
            "using Java, Python, JavaScript, and relational databases. Candidates will go through an aptitude test, "
            "programming round, and system design discussion. Official communication occurs only via @zohocorp.com.",
            0,
        ),
        (
            "Summer Analyst - Software Development",
            "Goldman Sachs",
            "campus.recruiting@gs.com",
            "https://www.goldmansachs.com/careers",
            "75000 INR/month",
            "Engineering Summer Analyst opportunity in Bengaluru/Hyderabad. Collaborate with global engineering teams "
            "to design low-latency financial services, write clean tested code, and automate CI/CD pipelines. "
            "Requires strong algorithms, OOP, and problem-solving skills. Apply via the official Goldman Sachs portal.",
            0,
        ),
        (
            "Cybersecurity Analyst Intern",
            "Palo Alto Networks",
            "university@paloaltonetworks.com",
            "https://jobs.paloaltonetworks.com",
            "$38/hour",
            "Work alongside our Security Operations team to analyze threat intelligence feeds, investigate alerts, "
            "and write Python automation scripts for log triage. Pursuing BS/MS in Cybersecurity or Computer Science. "
            "All interviews are conducted via official video conferencing with engineering managers.",
            0,
        ),
        (
            "Product Management Intern",
            "Atlassian",
            "recruiting@atlassian.com",
            "https://www.atlassian.com/company/careers",
            "60000 INR/month",
            "As a Product Management Intern at Atlassian, you will conduct user interviews, analyze product telemetry, "
            "write product requirement documents (PRDs), and partner with engineering and design teams on Jira features. "
            "Selection includes a product sense assignment and panel interviews.",
            0,
        ),
        (
            "Cloud DevOps Intern",
            "Red Hat",
            "talent-india@redhat.com",
            "https://www.redhat.com/en/jobs",
            "35000 INR/month",
            "Join Red Hat Pune as a DevOps Intern. Assist in managing Kubernetes clusters, writing Ansible playbooks, "
            "and improving CI/CD observability with Prometheus and Grafana. Familiarity with Linux, Docker, and Git "
            "is preferred. Hybrid work schedule with mentorship from principal engineers.",
            0,
        ),
        (
            "UX Research & Design Intern",
            "Figma",
            "careers@figma.com",
            "https://www.figma.com/careers",
            "$42/hour",
            "Figma is seeking a UX Design Intern for our San Francisco or remote US team. You will prototype user flows, "
            "run usability testing sessions, and iterate on design systems with senior product designers. Please submit "
            "a portfolio link demonstrating 2-3 end-to-end case studies.",
            0,
        ),
        (
            "Junior QA Automation Engineer",
            "Postman",
            "jobs@postman.com",
            "https://www.postman.com/company/careers",
            "10 LPA",
            "Hiring a Junior QA Automation Engineer to expand end-to-end API and UI test suites using JavaScript, "
            "Playwright, and Postman collections. You will triage regression bugs, maintain CI test stability, and "
            "collaborate closely with backend engineers. Two technical rounds plus hiring manager discussion.",
            0,
        ),
        (
            "Android Developer Intern",
            "PhonePe",
            "campus@phonepe.com",
            "https://www.phonepe.com/careers",
            "40000 INR/month",
            "Build reliable Android features in Kotlin for millions of users at PhonePe. Interns work on Jetpack "
            "Compose UI, network caching, and unit testing while paired with an engineering mentor. Apply through "
            "our official careers page; shortlisting is followed by coding and Android architecture interviews.",
            0,
        ),
        (
            "Associate Software Engineer",
            "Microsoft",
            "indiahire@microsoft.com",
            "https://careers.microsoft.com",
            "14 LPA",
            "Microsoft IDC Hyderabad is hiring Associate Software Engineers. Responsibilities include designing cloud "
            "microservices on Azure, writing C# or Python services, telemetry instrumentation, and participating in "
            "on-call rotations. Requires Bachelor degree in CS/IT and strong problem solving.",
            0,
        ),
        (
            "NLP Research Intern",
            "Sarvam AI",
            "careers@sarvam.ai",
            "https://www.sarvam.ai/careers",
            "50000 INR/month",
            "Work on multilingual Indian language models, dataset curation, and evaluation benchmarks. Candidates should "
            "have hands-on experience with HuggingFace Transformers, PyTorch, and Python. Evaluation consists of a "
            "technical take-home assignment and research discussion.",
            0,
        ),
        (
            "Embedded Systems Intern",
            "Qualcomm India",
            "university.relations@qualcomm.com",
            "https://www.qualcomm.com/company/careers",
            "45000 INR/month",
            "Qualcomm Hyderabad invites applications for Embedded Systems Interns. Work on C/C++ firmware drivers, "
            "RTOS debugging, and hardware-software co-verification. Candidates must be enrolled in ECE/EEE/CS "
            "programs with strong fundamentals in C programming and computer architecture.",
            0,
        ),
        (
            "Business Operations Analyst Intern",
            "Meesho",
            "talent@meesho.com",
            "https://www.meesho.io/careers",
            "25000 INR/month",
            "Support seller operations and supply chain analytics at Meesho Bengaluru. Build automated SQL reports, "
            "track fulfillment SLAs, and present weekly operational insights to category managers. Strong Excel "
            "and SQL skills required. Standard 3-round structured interview process.",
            0,
        ),
        (
            "Junior Content Writer (Tech)",
            "GeeksforGeeks",
            "hr@geeksforgeeks.org",
            "https://www.geeksforgeeks.org/careers",
            "4.5 LPA",
            "Seeking a Technical Content Writer in Noida to author clear tutorials on Python, Data Structures, and "
            "Web Development. Candidates will complete a short writing sample evaluation and technical review call. "
            "No fee or deposit is ever requested during hiring.",
            0,
        ),
        (
            "Digital Marketing Intern",
            "HubSpot",
            "university@hubspot.com",
            "https://www.hubspot.com/careers",
            "$26/hour",
            "Assist our growth marketing team with SEO keyword audits, campaign analytics, and A/B landing page tests. "
            "Ideal for marketing or communications students familiar with Google Analytics and copywriting. "
            "12-week structured summer internship with formal mentorship.",
            0,
        ),
        (
            "Software Developer Trainee",
            "Infosys",
            "talent.acquisition@infosys.com",
            "https://www.infosys.com/careers",
            "3.6 LPA",
            "Infosys is conducting off-campus recruitment for Systems Engineer / Software Developer Trainees. "
            "Selection strictly follows our official online test and virtual technical/HR interview. Infosys never "
            "charges any fee at any stage of the recruitment process.",
            0,
        ),
        (
            "Graduate Engineer Trainee",
            "Tata Consultancy Services",
            "careers@tcs.com",
            "https://www.tcs.com/careers",
            "3.5 LPA",
            "Apply via the official TCS NextStep portal for the Graduate Engineer Trainee role. Candidates must hold "
            "a B.E./B.Tech degree with strong programming knowledge in Java, Python, or C++. Selection includes "
            "the TCS NQT exam and panel interviews.",
            0,
        ),
        (
            "Financial Analyst Intern",
            "JPMorgan Chase",
            "early.careers@jpmorgan.com",
            "https://careers.jpmorgan.com",
            "55000 INR/month",
            "Join our Corporate & Investment Bank analytics team in Mumbai. Interns build financial models, "
            "prepare market research decks, and automate reporting workflows. Applicants undergo HireVue video "
            "assessment and superday interviews.",
            0,
        ),
        (
            "Backend Engineering Intern",
            "Zerodha",
            "jobs@zerodha.com",
            "https://zerodha.com/careers",
            "40000 INR/month",
            "Zerodha Tech is looking for interns passionate about open-source software, Linux, Go, Python, and "
            "PostgreSQL. Work on real internal tools and high-throughput trading infrastructure. Share your GitHub "
            "projects when applying through zerodha.com/careers.",
            0,
        ),
        (
            "Junior Graphic Designer",
            "Canva",
            "recruiting@canva.com",
            "https://www.canva.com/careers",
            "9 LPA",
            "Create visual templates, brand illustrations, and marketing assets alongside Canva's design team. "
            "Requires proficiency in Figma/Illustrator, strong typography sense, and a curated design portfolio. "
            "Structured portfolio walkthrough and design challenge included.",
            0,
        ),
        (
            "Data Engineering Intern",
            "Flipkart",
            "campus-hiring@flipkart.com",
            "https://www.flipkartcareers.com",
            "50000 INR/month",
            "Flipkart Data Platform team is hiring interns to work on Apache Spark, Airflow, and Python ETL pipelines. "
            "You will optimize data ingestion jobs and validate schema quality. Shortlisted students take an online "
            "coding test followed by technical interviews.",
            0,
        ),
        (
            "Site Reliability Engineering Intern",
            "Cloudflare",
            "university@cloudflare.com",
            "https://www.cloudflare.com/careers",
            "$40/hour",
            "Help scale Cloudflare's global edge network! Interns automate diagnostics in Go and Python, inspect "
            "Linux networking metrics, and improve incident response tooling. Must be pursuing a degree in CS or "
            "related field.",
            0,
        ),
        (
            "Python Flask Developer Intern",
            "InnovateX Labs",
            "hr@innovatexlabs.io",
            "https://innovatexlabs.io/careers",
            "18000 INR/month",
            "Early-stage SaaS startup seeking a Python Flask Developer Intern for 6 months (hybrid Pune). "
            "You will build REST endpoints, integrate SQLite/PostgreSQL queries, and write pytest test cases. "
            "Process: 30-min intro call, small GitHub assignment, and technical review.",
            0,
        ),
        (
            "Human Resources Intern",
            "CRED",
            "careers@cred.club",
            "https://careers.cred.club",
            "25000 INR/month",
            "Support campus recruitment coordination, interview scheduling, and candidate experience surveys at CRED "
            "Bengaluru. Strong written communication and organizational skills required. Apply via careers.cred.club.",
            0,
        ),
        (
            "Research & Development Intern",
            "Bosch Global Software",
            "careers@in.bosch.com",
            "https://www.bosch.in/careers",
            "22000 INR/month",
            "Work with automotive software engineers on ADAS simulation and Python data validation scripts in "
            "Bengaluru/Coimbatore. Requires knowledge of Python, Git, and basic linear algebra. Official campus "
            "recruitment process applies.",
            0,
        ),
        (
            "Junior Security Engineer",
            "BrowserStack",
            "talent@browserstack.com",
            "https://www.browserstack.com/careers",
            "11 LPA",
            "Conduct web application security assessments, review OWASP Top 10 vulnerabilities, and collaborate with "
            "developers to remediate findings. Experience with Burp Suite, Python, and cloud IAM is a plus.",
            0,
        ),
        (
            "Technical Support Associate",
            "Shopify",
            "talent@shopify.com",
            "https://www.shopify.com/careers",
            "$24/hour",
            "Remote Technical Support Associate helping merchants troubleshoot storefront themes, DNS settings, "
            "and payment gateway logs. Paid training provided by Shopify; company laptop shipped free of cost "
            "after formal offer acceptance.",
            0,
        ),
        (
            "AI/ML Engineering Intern",
            "NVIDIA",
            "university-recruiting@nvidia.com",
            "https://www.nvidia.com/en-us/about-nvidia/careers",
            "65000 INR/month",
            "Collaborate with deep learning engineers on model quantization and TensorRT inference optimization. "
            "Strong C++, Python, and PyTorch proficiency required. All interviews take place over official NVIDIA "
            "video channels.",
            0,
        ),
        (
            "Web Development Intern",
            "LocalCraft Studio",
            "jobs@localcraftstudio.com",
            "https://localcraftstudio.com",
            "15000 INR/month",
            "Small boutique web agency hiring a 3-month remote Web Development Intern. Tasks include responsive HTML5, "
            "CSS3, Bootstrap 5 layouts, and JavaScript interactivity. Stipend Rs 15,000/month paid via bank transfer "
            "after standard interview and portfolio review.",
            0,
        ),
        (
            "Software Testing Intern",
            "Persistent Systems",
            "campus@persistent.com",
            "https://www.persistent.com/careers",
            "20000 INR/month",
            "Join our QA team in Nagpur/Pune to write test cases, perform manual and Selenium automation testing, "
            "and log defects in Jira. Ideal for final-year CS/IT students. Selection via aptitude and technical interview.",
            0,
        ),
        (
            "Operations & Supply Chain Intern",
            "Delhivery",
            "careers@delhivery.com",
            "https://www.delhivery.com/careers",
            "22000 INR/month",
            "Analyze hub throughput metrics, optimize route scheduling spreadsheets, and assist regional operations "
            "leads in Gurugram. Proficiency in Excel, SQL, and analytical problem-solving expected.",
            0,
        ),
        (
            "Junior Python Backend Engineer",
            "Groww",
            "hiring@groww.in",
            "https://groww.in/careers",
            "12 LPA",
            "Develop resilient backend microservices for mutual fund and equity order workflows using Python, FastAPI, "
            "and Kafka. Requires strong database fundamentals and unit testing discipline.",
            0,
        ),
        (
            "Software Engineer Intern",
            "Google",
            "university-hiring@google.com",
            "https://buildyourfuture.withgoogle.com",
            "80000 INR/month",
            "Google STEP / SWE Intern for undergraduate students in Computer Science. Build production-quality software "
            "across Search, Cloud, or Android teams. Selection is strictly merit-based through coding assessments "
            "and technical interviews; Google never asks candidates for money.",
            0,
        ),
        (
            "Data Science Trainee",
            "Mu Sigma",
            "campus.recruiting@mu-sigma.com",
            "https://www.mu-sigma.com/careers",
            "5 LPA",
            "Trainee Decision Scientist role in Bengaluru. Learn applied statistics, Python, SQL, and business "
            "storytelling to solve Fortune 500 analytics problems. Official aptitude test and case interview.",
            0,
        ),
        (
            "Frontend React Intern",
            "CleverTap",
            "careers@clevertap.com",
            "https://clevertap.com/careers",
            "30000 INR/month",
            "Build interactive analytics charts and customer journey builders using React, Chart.js, and TypeScript "
            "in Mumbai. Submit resume and GitHub links; shortlisted candidates complete a live coding round.",
            0,
        ),
        (
            "Campus Software Intern",
            "Cisco Systems",
            "university@cisco.com",
            "https://jobs.cisco.com",
            "45000 INR/month",
            "Cisco Bengaluru is hiring final-year students for Software Engineer Internships working on network "
            "automation APIs in Python and Golang. Official online assessment followed by technical and HR interviews.",
            0,
        ),
        (
            "Junior Data Engineer",
            "ThoughtWorks",
            "recruiting@thoughtworks.com",
            "https://www.thoughtworks.com/careers",
            "9.5 LPA",
            "Join ThoughtWorks as a Junior Data Engineer. Pair-program with consultants to build clean data pipelines, "
            "write automated tests, and practice agile software craftsmanship. Apply via thoughtworks.com/careers.",
            0,
        ),
        (
            "Content & Social Media Intern",
            "Zomato",
            "careers@zomato.com",
            "https://www.zomato.com/careers",
            "20000 INR/month",
            "Assist our brand team in drafting engaging social copy, tracking campaign engagement metrics, and "
            "coordinating with designers in Gurugram. Portfolio of past writing or campus club work required.",
            0,
        ),
        (
            "IT Support Intern",
            "SAP Labs India",
            "earlytalent@sap.com",
            "https://jobs.sap.com",
            "35000 INR/month",
            "Support internal IT asset provisioning, ticket triage, and basic Linux/Windows troubleshooting at SAP Labs "
            "Bengaluru. Great opportunity for IT diploma or B.Sc/BCA students.",
            0,
        ),
        (
            "Research Analyst Intern",
            "NITI Aayog / GovTech Fellowship",
            "fellowship@nic.in",
            "https://www.niti.gov.in",
            "25000 INR/month",
            "Policy and data research internship analyzing public digital infrastructure datasets using Python and Excel. "
            "Selection based on academic transcript, statement of purpose, and panel interview.",
            0,
        ),
        (
            "Junior DevOps Engineer",
            "Hasura",
            "careers@hasura.io",
            "https://hasura.io/careers",
            "11 LPA",
            "Maintain Kubernetes deployments, Terraform infrastructure-as-code, and CI/CD pipelines for Hasura Cloud. "
            "Remote-friendly role with transparent technical interview stages.",
            0,
        ),
        (
            "Associate Product Designer",
            "Paytm",
            "design.hiring@paytm.com",
            "https://paytm.com/careers",
            "8.5 LPA",
            "Design intuitive mobile payment flows, conduct user testing, and collaborate with product managers and "
            "engineers in Noida. Portfolio review and whiteboard design exercise required.",
            0,
        ),
        (
            "Python Automation Intern",
            "Oracle India",
            "campus-india@oracle.com",
            "https://careers.oracle.com",
            "45000 INR/month",
            "Automate cloud infrastructure validation tests using Python, REST APIs, and OCI SDKs in Bengaluru. "
            "Pursuing B.Tech/M.Tech in CS/ECE; technical coding round required.",
            0,
        ),
        (
            "Software Development Intern",
            "Intuit India",
            "university_recruiting@intuit.com",
            "https://www.intuit.com/careers",
            "55000 INR/month",
            "Build customer-facing fintech features in Java and React alongside Intuit engineers in Bengaluru. "
            "Competitive stipend, structured mentorship, and zero fees at any stage.",
            0,
        ),
        (
            "Mechanical CAD Intern",
            "Mahindra & Mahindra",
            "campus.hiring@mahindra.com",
            "https://www.mahindra.com/careers",
            "20000 INR/month",
            "Assist EV powertrain engineers with 3D CAD modeling in SolidWorks and tolerance analysis at our Pune "
            "R&D center. On-site internship requiring mechanical engineering coursework.",
            0,
        ),
        (
            "Backend Developer (Node.js)",
            "Urban Company",
            "tech-hiring@urbancompany.com",
            "https://www.urbancompany.com/careers",
            "13 LPA",
            "Design scalable scheduling and service marketplace APIs using Node.js, TypeScript, and MongoDB. "
            "Process includes machine coding round, problem solving, and architecture discussion.",
            0,
        ),
        (
            "Cybersecurity & Risk Intern",
            "EY India",
            "campus.careers@in.ey.com",
            "https://www.ey.com/en_in/careers",
            "30000 INR/month",
            "Support enterprise IT risk assessments, vulnerability scanning reviews, and ISO 27001 documentation. "
            "Candidates should possess basic networking knowledge and strong analytical writing.",
            0,
        ),
    ]

    rows = []
    for item in fraud_samples + legit_samples:
        rows.append(
            {
                "job_title": item[0],
                "company_name": item[1],
                "recruiter_email": item[2],
                "company_website": item[3],
                "salary_offered": item[4],
                "job_description": item[5],
                "label": item[6],
            }
        )
    return pd.DataFrame(rows)


def ensure_dataset_csv(csv_path):
    """Create the dataset CSV on disk if it does not exist, and return the DataFrame."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path):
        df = build_training_samples()
        df.to_csv(csv_path, index=False)
        return df
    return pd.read_csv(csv_path).fillna("")
