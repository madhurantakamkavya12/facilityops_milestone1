import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class PlatformConfig:
    facility_id: int = 1
    facility_name: str = "Apex Corporate Tower (Office HQ)"
    facility_type: str = "Corporate Office Building"
    location: str = "Tech Park District, Floors 1-10"
    total_floors: int = 10
    gross_sqft: int = 145000

    # Utility & Sustainability Constants
    tariff_usd_per_kwh: float = 0.14
    peak_demand_charge_per_kw: float = 14.50
    water_usd_per_kl: float = 2.00
    carbon_kg_per_kwh: float = 0.417

    # Database & Security Tokens (supports PostgreSQL URL or local SQLite)
    db_url: str = os.getenv("DATABASE_URL", "sqlite:///facilityops.db")
    db_access_token: str = os.getenv("DB_ACCESS_TOKEN", "fops_dev_token_m1_9a82c4")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")


CONFIG = PlatformConfig()