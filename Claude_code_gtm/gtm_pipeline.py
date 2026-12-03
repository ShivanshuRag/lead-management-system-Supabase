import json
import logging
import socket
import time
from typing import Any, Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler("gtm_pipeline_errors.log"), logging.StreamHandler()],
)
logger = logging.getLogger("GTMPipeline")


def make_api_request_with_retry(
    url: str, payload: Dict[str, Any], max_retries: int = 3, backoff_factor: float = 2.0
) -> Optional[Dict[str, Any]]:
  """Sends an HTTP POST request with exponential backoff for resilience."""
  headers = {"Content-Type": "application/json"}
  data = json.dumps(payload).encode("utf-8")

  for attempt in range(1, max_retries + 1):
    try:
      logger.info(
          f"Sending request to {url} (Attempt {attempt}/{max_retries})"
      )
      request = Request(url, data=data, headers=headers, method="POST")
      with urlopen(request, timeout=10) as response:
        body = response.read().decode("utf-8")
        return json.loads(body)

    except (TimeoutError, socket.timeout):
      logger.warning(
          f"Request timeout encountered on attempt {attempt} for URL: {url}"
      )
    except HTTPError as e:
      status_code = e.code
      e.close()
      logger.error(
          f"HTTP Request failed on attempt {attempt}. Status: {status_code},"
          f" Error: {e}"
      )

      # Do not retry on client-side errors (except 429 Rate Limit)
      if 400 <= status_code < 500 and status_code != 429:
        logger.error(
            f"Client error {status_code} encountered. Aborting retries."
        )
        break
    except URLError as e:
      if isinstance(e.reason, (TimeoutError, socket.timeout)):
        logger.warning(
            f"Request timeout encountered on attempt {attempt} for URL: {url}"
        )
      else:
        logger.error(
            f"HTTP Request failed on attempt {attempt}. Status: None,"
            f" Error: {e.reason}"
        )
    except json.JSONDecodeError as jde:
      logger.error(
          f"Failed to parse response JSON on attempt {attempt}: {jde}"
      )

    if attempt < max_retries:
      sleep_time = backoff_factor**attempt
      logger.info(f"Retrying in {sleep_time} seconds...")
      time.sleep(sleep_time)

  logger.error(f"All {max_retries} retry attempts failed for URL: {url}")
  return None


def process_webhook_payload(raw_data: str) -> Optional[Dict[str, Any]]:
  """Safely parses incoming JSON strings and handles decoding failures."""
  try:
    parsed_data = json.loads(raw_data)
    return parsed_data
  except json.JSONDecodeError as jde:
    logger.error(f"Failed to parse incoming JSON payload: {jde}")
    return None
  except Exception as ex:
    logger.error(f"Unexpected error during payload processing: {ex}")
    return None