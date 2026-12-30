"""Optional browser regression test. Run with Playwright and Chromium, no GPU."""

import json
import os
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright


def request(slot, name, rate):
    return {
        "slot": slot,
        "request_id": name,
        "session_id": "s" * 128,
        "workspace_id": "ws",
        "endpoint": "/v1/chat/completions",
        "phase": "decoding" if rate else "prefilling",
        "generated_tokens": 20 if rate else 0,
        "prompt_tokens": 262000,
        "elapsed_ms": 3000,
        "live_ttft_ms": 1200 if rate else None,
        "live_tok_s": rate,
    }


class DashboardBrowserTest(unittest.TestCase):
    def test_slot_lifecycle(self):
        html = (Path(__file__).parents[1] / "tools/dashboard.html").read_text()
        html = html.replace('data-auth="required"', 'data-auth="anonymous"', 1)
        a, b, c = request(2, "a" * 128, 20), request(0, "b", 24), request(1, "c", 0)
        state = {
            "ts": 1,
            "health": {"engine": {"batch_slots": 3, "alive": True}},
            "metrics": {
                "queued_requests": 1,
                "batch_slots": 3,
                "decode_tok_s": 7,
                "kv_cache_vram_mib": 10240,
                "effective_l1_bytes": 7500 << 20,
            },
            "waiting_requests": [
                {
                    "request_id": "wait",
                    "endpoint": "/v1/responses",
                    "wait_ms": 20,
                    "prompt_tokens": 42,
                }
            ],
            "active_slots": [a, b, c],
            "active_request": a,
            "timeseries": [
                {"ts": 1, "slot_tok_s": [24, 0, 20], "total_decode_tok_s": 44}
            ],
        }
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route(
                "**/*", lambda route: route.fulfill(content_type="text/html", body=html)
            )
            page.add_init_script("""
                window.fetch = async url => {
                  if (url.endsWith('/state')) return Response.json(window.initial);
                  if (url.endsWith('/stream')) return new Response(new ReadableStream({
                    start(stream) {
                      window.pushSnapshot = x => stream.enqueue(new TextEncoder().encode(
                        'data: ' + JSON.stringify(x) + '\\n\\n'));
                    }
                  }));
                  window.sent = url;
                  return new Promise(() => {});
                };
            """)
            page.add_init_script("window.initial = " + json.dumps(state))
            page.goto("http://dashboard.test/")
            page.wait_for_selector("#slotGrid .slot-card", timeout=5000)
            self.assertEqual(page.locator("#slotGrid dd").count(), 12)
            self.assertEqual(page.locator("#liveTotal").inner_text(), "44.0 tok/s")
            self.assertEqual(page.locator("#prefillCount").inner_text(), "1")
            self.assertEqual(page.locator("#l1Budget").text_content(), "7,500.0 MiB")
            self.assertIn("Slot 3", page.locator("#legendThroughput").inner_text())
            page.locator("#queueDetails summary").click()
            self.assertIn("wait", page.locator("#queueRows").inner_text())
            page.locator('[data-view="inference"]').first.click()
            self.assertTrue(page.locator("#liveBoard").is_visible())
            page.locator(".slot-detail summary").first.click()
            for width in (1440, 1024, 390, 320):
                page.set_viewport_size({"width": width, "height": 900})
                self.assertTrue(
                    page.locator("#liveBoard").evaluate(
                        "e => e.scrollWidth <= e.clientWidth"
                    ),
                    width,
                )
            cancel = page.locator('[data-req-id="b"]')
            cancel.click()
            self.assertEqual(page.evaluate("window.sent"), "/v1/requests/b/cancel")
            self.assertTrue(cancel.is_disabled())

            def push(slots):
                state.update(
                    active_slots=slots, active_request=slots[0] if slots else None
                )
                page.evaluate("s => window.pushSnapshot(s)", state)
                page.wait_for_function(
                    "n => document.querySelectorAll('#slotGrid [data-req-id]').length === n",
                    arg=len(slots),
                    timeout=2000,
                )

            # An older worker sends only the completed request's rate in its history.
            state["ts"] = 2
            state["timeseries"] = [{"ts": 2, "decode_tok_s": 7}]
            state["metrics"].pop("effective_l1_bytes")
            push([c, b])
            self.assertEqual(page.locator("#l1Budget").text_content(), "—")
            self.assertEqual(page.locator("#liveTotal").inner_text(), "24.0 tok/s")
            self.assertTrue(cancel.is_disabled())
            push([request(0, "replacement", 12)])
            self.assertTrue(page.locator('[data-req-id="replacement"]').is_enabled())
            push([])
            self.assertEqual(page.locator(".slot-card.idle").count(), 3)
            state.pop("active_slots")
            state.pop("waiting_requests")
            state["metrics"] = {}
            state["health"]["engine"].pop("batch_slots")
            state["active_request"] = {k: v for k, v in b.items() if k != "slot"}
            page.evaluate("s => window.pushSnapshot(s)", state)
            page.wait_for_selector('[data-req-id="b"]', timeout=2000)
            self.assertEqual(page.locator(".slot-card").count(), 1)
            self.assertEqual(page.locator("#actQueue").inner_text(), "—")
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
