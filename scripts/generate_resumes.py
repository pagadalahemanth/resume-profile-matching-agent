"""Generate 100 diverse fictional resumes (preserving existing ones) + 3 sample JDs."""

from pathlib import Path
import random
from docx import Document as DocxDocument
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
RESUMES_DIR = ROOT / "workspace" / "resumes"
JDS_DIR = ROOT / "workspace" / "jds"

# Anchor candidates specifically crafted for reproducible React, Python, and John-vs-Jane testing
ANCHOR_RESUMES = [
    (
        "john_carter.txt",
        "John Carter\nSenior Frontend Engineer\nEmail: john.carter@example.com\n\n"
        "PROFILE\nSenior Frontend Engineer with 6 years of experience building scalable React and TypeScript web applications.\n\n"
        "TECHNICAL SKILLS\n- React, TypeScript, JavaScript, Next.js, Redux, Tailwind CSS\n"
        "- GraphQL, REST APIs, Jest, Cypress, Docker, AWS (S3, CloudFront)\n\n"
        "EXPERIENCE\nSenior Frontend Engineer | Horizon Cloud Apps | 2022-2026\n"
        "- Architected multi-tenant React + TypeScript dashboards serving 120k daily active users.\n"
        "- Reduced bundle load time by 42% using Next.js code splitting and memoization.\n"
        "- Mentored 4 junior developers and maintained 90% Jest test coverage.\n"
        "Frontend Developer | BrightPath Systems | 2020-2022\n"
        "- Built reusable React component library and integrated REST APIs.\n\n"
        "EDUCATION\nB.S. Computer Science | Pacific State University | 2020\n"
        "DEMO RESUME - FICTIONAL SAMPLE DATA.",
    ),
    (
        "jane_wilson.txt",
        "Jane Wilson\nFrontend Developer\nEmail: jane.wilson@example.com\n\n"
        "PROFILE\nFrontend Developer with 3 years of experience creating responsive UI interfaces in React and CSS.\n\n"
        "TECHNICAL SKILLS\n- React, JavaScript, HTML5, CSS3, Sass, Bootstrap\n"
        "- Git, Figma, basic REST API integration\n\n"
        "EXPERIENCE\nFrontend Developer | PixelCraft Digital | 2023-2026\n"
        "- Built marketing pages and internal admin dashboards using React and JavaScript.\n"
        "- Collaborated with UX designers to turn Figma wireframes into responsive views.\n"
        "- Note: No production TypeScript, Next.js, Docker, or AWS experience yet.\n\n"
        "EDUCATION\nB.A. Web Design | Metro College | 2023\n"
        "DEMO RESUME - FICTIONAL SAMPLE DATA.",
    ),
    (
        "priya_patel.txt",
        "Priya Patel\nStaff Full-Stack Engineer\nEmail: priya.patel@example.com\n\n"
        "PROFILE\nFull-Stack Engineer with 7 years of experience across React, TypeScript, Python, FastAPI, Docker, and AWS.\n\n"
        "TECHNICAL SKILLS\n- React, TypeScript, Next.js, Node.js, Python, FastAPI\n"
        "- PostgreSQL, Redis, Docker, Kubernetes, AWS, Terraform\n\n"
        "EXPERIENCE\nLead Engineer | Apex FinTech | 2021-2026\n"
        "- Led end-to-end delivery of React + TypeScript portals backed by Python FastAPI microservices on AWS EKS.\n"
        "Software Engineer | Nova Tech | 2019-2021\n"
        "- Built CI/CD pipelines with Docker and automated API testing.\n\n"
        "EDUCATION\nM.S. Software Engineering | Western Tech | 2019\n"
        "DEMO RESUME - FICTIONAL SAMPLE DATA.",
    ),
    (
        "marcus_lee.txt",
        "Marcus Lee\nFrontend Engineer\nEmail: marcus.lee@example.com\n\n"
        "PROFILE\nFrontend Engineer with 2 years of experience using React, JavaScript, and basic TypeScript.\n\n"
        "TECHNICAL SKILLS\n- React, JavaScript, TypeScript, Tailwind CSS, Git\n\n"
        "EXPERIENCE\nJunior Frontend Developer | Civic Apps | 2024-2026\n"
        "- Implemented React forms and dashboard charts for state portals.\n"
        "- Learning Next.js and Docker in side projects.\n\n"
        "EDUCATION\nB.S. Information Systems | Bay University | 2024\n"
        "DEMO RESUME - FICTIONAL SAMPLE DATA.",
    ),
    (
        "elena_rostova.txt",
        "Elena Rostova\nSenior Python & AI Backend Engineer\nEmail: elena.rostova@example.com\n\n"
        "PROFILE\nSenior Backend Engineer with 6 years of experience in Python, FastAPI, LangGraph, RAG, Docker, and AWS.\n\n"
        "TECHNICAL SKILLS\n- Python, FastAPI, Django, PostgreSQL, Redis, FAISS\n"
        "- LangChain, LangGraph, Docker, Kubernetes, AWS, pytest\n\n"
        "EXPERIENCE\nSenior Backend Engineer | VectorLabs AI | 2021-2026\n"
        "- Built high-throughput Python FastAPI APIs and hybrid RAG pipelines handling 5M documents.\n\n"
        "EDUCATION\nM.Sc. Computer Science | Summit Institute | 2020\n"
        "DEMO RESUME - FICTIONAL SAMPLE DATA.",
    ),
]

TRACKS = [
    ("Python Backend Engineer", ["Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Docker", "pytest"]),
    ("Java Backend Developer", ["Java", "Spring Boot", "Kafka", "Oracle", "PostgreSQL", "Maven", "Docker"]),
    ("Data Engineer", ["Python", "SQL", "Spark", "Airflow", "Snowflake", "dbt", "AWS"]),
    ("Data Scientist", ["Python", "pandas", "scikit-learn", "PyTorch", "SQL", "MLflow", "Statistics"]),
    ("DevOps / SRE", ["Kubernetes", "Terraform", "AWS", "Docker", "Linux", "GitHub Actions", "Prometheus"]),
    ("Mobile Developer", ["Flutter", "Dart", "Swift", "Kotlin", "Firebase", "REST APIs", "Git"]),
    ("QA Automation Engineer", ["Selenium", "Playwright", "Python", "Java", "CI/CD", "API Testing", "Jira"]),
    ("Go Cloud Engineer", ["Go", "gRPC", "Kubernetes", "Docker", "PostgreSQL", "Redis", "AWS"]),
]

FIRST_NAMES = [
    "Aarav", "Liam", "Noah", "Oliver", "Ethan", "Lucas", "Mason", "Logan", "Arjun", "Vikram",
    "Sophia", "Emma", "Olivia", "Ava", "Mia", "Neha", "Ananya", "Chloe", "Grace", "Zoe",
    "Kabir", "Dev", "Nikhil", "Hannah", "Maya", "Rachel", "Samuel", "David", "Caleb", "Isaac",
]
LAST_NAMES = [
    "Sharma", "Patel", "Gupta", "Singh", "Nair", "Chen", "Wang", "Kim", "Park", "Lopez",
    "Garcia", "Miller", "Davis", "Brown", "Taylor", "Clark", "Lewis", "Walker", "Hall", "Young",
]
COMPANIES = [
    "Nimbus Systems", "Summit Digital", "BlueWave Tech", "Vanguard Cloud", "Orion Data",
    "ClearPath Labs", "Velocity Software", "Evergreen Analytics", "Pulse Networks", "Harbor Apps",
]

SAMPLE_JDS = {
    "frontend_react_senior.txt": (
        "Senior Frontend Engineer (React + TypeScript)\n"
        "We are hiring a Senior Frontend Engineer with 3+ years of experience.\n"
        "Must-Have Skills: React, TypeScript, REST APIs, and minimum 3 years of frontend experience.\n"
        "Nice-to-Have Skills: Next.js, Docker, AWS, Jest.\n"
        "Responsibilities: Build responsive customer dashboards, mentor junior engineers, and optimize bundle performance."
    ),
    "python_ai_backend.txt": (
        "Senior Python Backend / AI Engineer\n"
        "Looking for a backend engineer with 4+ years of production Python experience.\n"
        "Must-Have Skills: Python, FastAPI, PostgreSQL, Docker.\n"
        "Nice-to-Have Skills: AWS, Kubernetes, LangGraph, FAISS.\n"
        "Responsibilities: Architect microservices and RAG-backed APIs."
    ),
    "fullstack_developer.txt": (
        "Full-Stack Engineer\n"
        "Seeking a Full-Stack Developer with 3+ years of experience building end-to-end web products.\n"
        "Must-Have Skills: React, Python or Node.js, SQL/PostgreSQL.\n"
        "Nice-to-Have Skills: TypeScript, Docker, AWS.\n"
    ),
}


def _save_txt(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


def _save_docx(path: Path, name: str, role: str, years: int, skills: list[str], company: str):
    doc = DocxDocument()
    doc.add_heading(name, level=1)
    doc.add_paragraph(f"{role} | Email: {name.lower().replace(' ', '.')}@example.com")
    doc.add_heading("Profile", level=2)
    doc.add_paragraph(f"{role} with {years} years of experience delivering reliable production systems.")
    doc.add_heading("Technical Skills", level=2)
    doc.add_paragraph(", ".join(skills))
    doc.add_heading("Experience", level=2)
    doc.add_paragraph(f"{role} | {company} | {2026 - years}-2026")
    doc.add_paragraph(f"- Designed and maintained core modules using {skills[0]} and {skills[1]}.")
    doc.add_paragraph(f"- Collaborated across product and QA using {skills[2]}.")
    doc.add_heading("Education", level=2)
    doc.add_paragraph("B.Tech Computer Science | Example Technical University")
    doc.add_paragraph("DEMO RESUME - FICTIONAL SAMPLE DATA.")
    doc.save(str(path))


def _save_pdf(path: Path, name: str, role: str, years: int, skills: list[str], company: str):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(10, 10, 10)
    pdf.set_auto_page_break(auto=True, margin=10)
    width = 190
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(width, 9, name)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(width, 7, f"{role} | Email: {name.lower().replace(' ', '.')}@example.com")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(width, 7, "PROFILE")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(width, 7, f"{role} with {years} years of experience specializing in {', '.join(skills[:3])}.")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(width, 7, "TECHNICAL SKILLS")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(width, 7, ", ".join(skills))
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(width, 7, "EXPERIENCE")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(width, 7, f"{role} | {company} | {2026 - years}-2026")
    pdf.multi_cell(width, 7, f"- Delivered production features with {skills[0]}, {skills[1]}, and {skills[3]}.")
    pdf.ln(2)
    pdf.multi_cell(width, 7, "DEMO RESUME - FICTIONAL SAMPLE DATA.")
    pdf.output(str(path))


def main():
    random.seed(42)
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    JDS_DIR.mkdir(parents=True, exist_ok=True)

    for fname, txt in ANCHOR_RESUMES:
        _save_txt(RESUMES_DIR / fname, txt)

    for jd_name, jd_body in SAMPLE_JDS.items():
        _save_txt(JDS_DIR / jd_name, jd_body)

    existing_count = len([p for p in RESUMES_DIR.iterdir() if p.is_file()])
    needed = max(0, 100 - existing_count)

    used_stems = {p.stem.lower() for p in RESUMES_DIR.iterdir() if p.is_file()}
    created = 0
    i = 0
    while created < needed:
        fn = FIRST_NAMES[i % len(FIRST_NAMES)]
        ln = LAST_NAMES[(i // len(FIRST_NAMES) + i * 3) % len(LAST_NAMES)]
        name = f"{fn} {ln}"
        stem = f"{fn.lower()}_{ln.lower()}_{i+1:03d}"
        i += 1
        if stem in used_stems:
            continue
        used_stems.add(stem)

        role, pool = TRACKS[created % len(TRACKS)]
        years = random.randint(1, 9)
        skills = random.sample(pool, k=min(len(pool), 5))
        company = COMPANIES[created % len(COMPANIES)]

        fmt = [".txt", ".docx", ".pdf"][created % 3]
        target = RESUMES_DIR / f"{stem}{fmt}"
        if fmt == ".txt":
            body = (
                f"{name}\n{role}\nEmail: {stem}@example.com\n\n"
                f"PROFILE\n{role} with {years} years of experience.\n\n"
                f"TECHNICAL SKILLS\n- {', '.join(skills)}\n\n"
                f"EXPERIENCE\n{role} | {company} | {2026 - years}-2026\n"
                f"- Built and scaled systems using {skills[0]}, {skills[1]}, and {skills[2]}.\n\n"
                f"EDUCATION\nB.S. Computer Science | State University\n"
                "DEMO RESUME - FICTIONAL SAMPLE DATA."
            )
            _save_txt(target, body)
        elif fmt == ".docx":
            _save_docx(target, name, role, years, skills, company)
        else:
            _save_pdf(target, name, role, years, skills, company)
        created += 1

    total = len([p for p in RESUMES_DIR.iterdir() if p.is_file()])
    print(f"Workspace ready: {total} resumes in {RESUMES_DIR} and {len(SAMPLE_JDS)} JDs in {JDS_DIR}.")


if __name__ == "__main__":
    main()
