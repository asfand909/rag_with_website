import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

BASE_URL = "https://hubcom.co"

def get_all_links():
    return [
        f"{BASE_URL}/services/database-managed-services/",
        f"{BASE_URL}/services/robotic-process-automation-services/",
        f"{BASE_URL}/services/robotic-process-automation-services/case-studies/rpa-in-manufacturing/",
        f"{BASE_URL}/about-us/",
        f"{BASE_URL}/contact-us/",
    ]

def scrape_page(url: str) -> str:
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")

    driver = webdriver.Chrome(options=options)
    try:
        print(f"🌐 Opening {url}")
        driver.get(url)

        WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        time.sleep(2)

        text = driver.find_element(By.TAG_NAME, "body").text
        print(f"📑 Extracted preview from {url}:\n{text[:300]}...\n")
        return text.strip()
    except Exception as e:
        print(f"❌ Failed to scrape {url} → {e}")
        return ""
    finally:
        driver.quit()

if __name__ == "__main__":
    for link in get_all_links():
        scrape_page(link)
        time.sleep(2)
