import http.client
import json
import threading
import time
import unittest
from unittest.mock import patch

import media_bridge as bridge
import relay_media as relay
import test_media_transport as fixtures
from relay_jobs import ResponseJobs

FIRST = b'data: {"type":"response.created"}\n\n'
LATER = b'data: {"type":"response.completed","padding":"' + b'Q' * 78000 + b'"}\n\n'


class Upstream:
    status = 200
    headers = {'content-type': 'text/event-stream', 'x-request-id': 'test-wire-responses'}

    def __enter__(self):
        self.parts = iter((FIRST, LATER, b''))
        return self

    def __exit__(self, *args):
        pass

    def read1(self, size):
        data = next(self.parts)
        if data == LATER:
            time.sleep(.07)
        return data


class ReliableBridgeTests(unittest.TestCase):
    def setUp(self):
        self.expected = fixtures.Tests().body()
        self.upstream_sends = []
        self.relay_events = []
        self.bridge_events = []
        self.before_chunk = set()

        def upstream(request, timeout):
            self.upstream_sends.append(request.data)
            self.assertEqual(timeout, 600)
            time.sleep(.08)
            return Upstream()

        self.jobs = ResponseJobs(self.relay_events.append, upstream)
        self.patchers = [
            patch.object(relay, 'JOBS', self.jobs),
            patch.object(relay, 'CACHE', relay.AssetCache()),
            patch.object(bridge, 'record', self.bridge_events.append),
            patch.object(bridge, 'HEADER_WAIT', 3),
            patch.object(bridge, 'PRE_SUBMISSION_WAIT', 3),
            patch.object(bridge, 'IDLE_WAIT', 3),
            patch.object(bridge, 'LINK_RECOVERY', 1),
            patch.object(bridge, 'POLL_INTERVAL', .01),
        ]
        for item in self.patchers:
            item.start()
            self.addCleanup(item.stop)
        self.local = relay.http.server.ThreadingHTTPServer(('127.0.0.1', 0), relay.Relay)
        port = patch.object(bridge, 'UPSTREAM_PORT', self.local.server_port)
        port.start()
        self.addCleanup(port.stop)
        self.server = bridge.http.server.ThreadingHTTPServer(('127.0.0.1', 0), bridge.Bridge)
        for server in (self.local, self.server):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

    def request(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=6)
        try:
            conn.request('POST','/v1/responses',self.expected,headers={'Authorization':fixtures.AUTH})
            response = conn.getresponse()
            return response.status, response.getheader('x-request-id'), response.read()
        finally:
            conn.close()

    def test_exact_stream_after_asset_upload_and_both_relay_reply_drops(self):
        exchange = bridge.exchange
        steps = set()

        def disconnect(method, path, headers, body=None, timeout=8):
            result = exchange(method, path, headers, body, timeout)
            if method == 'PUT' and 'asset' not in steps:
                steps.add('asset')
                raise http.client.RemoteDisconnected()
            if method == 'POST' and '/relay-jobs/' in path and 'submit' not in steps:
                steps.add('submit')
                raise http.client.RemoteDisconnected()
            if method == 'GET' and '/relay-jobs/' in path and result[2] and 'read' not in steps:
                steps.add('read')
                raise http.client.IncompleteRead(result[2][:12])
            return result

        with patch.object(bridge,'exchange',disconnect):
            status, request_id, body = self.request()
        self.assertEqual((status,request_id,body),(200,'test-wire-responses',FIRST+LATER))
        self.assertEqual(steps,{'asset','submit','read'})
        self.assertEqual(self.upstream_sends,[self.expected])
        info, = self.bridge_events
        self.assertTrue(info['submission_reply_lost'])
        self.assertEqual((info['asset_reconnections'],info['result_reconnections']),(1,1))
        self.assertEqual(info['response_bytes'],len(body))

    def test_headers_reach_client_while_first_body_byte_is_pending(self):
        self.expected = b'{"input":[],"stream":true}'
        release_body = threading.Event()

        class SlowBody(Upstream):
            def read1(self, size):
                if not release_body.wait(2):
                    raise TimeoutError("Client did not receive headers before the body")
                return super().read1(size)

        def open_upstream(request, timeout):
            self.assertEqual(timeout, 600)
            self.upstream_sends.append(request.data)
            return SlowBody()

        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        try:
            with patch.object(self.jobs, 'open', open_upstream):
                conn.request('POST', '/v1/responses', self.expected, headers={'Authorization': fixtures.AUTH})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                release_body.set()
                self.assertEqual(response.read(), FIRST + LATER)
        finally:
            release_body.set()
            conn.close()
        self.assertEqual(self.upstream_sends, [self.expected])

    def test_failed_after_headers_has_truncated_http_framing_and_one_post(self):
        self.expected = b'{"input":[],"stream":true}'
        seen_first_bytes = threading.Event()

        class InterruptedBody(Upstream):
            def read1(self, size):
                item = super().read1(size)
                if item == LATER:
                    seen_first_bytes.wait(2)
                    raise TimeoutError("Upstream stopped")
                return item

        def open_upstream(request, timeout):
            self.upstream_sends.append(request.data)
            return InterruptedBody()

        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        try:
            with patch.object(self.jobs, 'open', open_upstream):
                conn.request('POST', '/v1/responses', self.expected, headers={'Authorization': fixtures.AUTH})
                response = conn.getresponse()
                self.assertEqual(response.read(len(FIRST)), FIRST)
                seen_first_bytes.set()
                with self.assertRaises(http.client.IncompleteRead):
                    response.read()
        finally:
            seen_first_bytes.set()
            conn.close()
        self.assertEqual(self.upstream_sends, [self.expected])

    def test_missing_or_lost_job_never_repeats_model_post(self):
        self.expected = b'{"input":[],"stream":true}'
        exchange = bridge.exchange
        submissions = []

        def disconnect(method, path, headers, body=None, timeout=8):
            if method == 'POST' and '/relay-jobs/' in path:
                submissions.append(path)
                raise http.client.RemoteDisconnected()
            return exchange(method, path, headers, body, timeout)

        with patch.object(bridge,'exchange',disconnect), patch.object(bridge,'HEADER_WAIT',.3):
            status, _, _ = self.request()
        self.assertEqual(status,502)
        self.assertEqual(len(submissions),1)
        self.assertEqual(self.upstream_sends,[])

    def test_asset_expiry_does_not_submit_model_after_provider_deadline(self):
        def slow_assets(*args):
            time.sleep(.06)

        with patch.object(bridge,'prepare_assets',slow_assets), patch.object(bridge,'PRE_SUBMISSION_WAIT',.03):
            status, _, _ = self.request()
        self.assertEqual(status,502)
        self.assertEqual(self.upstream_sends,[])
        self.assertEqual(self.bridge_events[0]['phase'],'asset_upload')

    def test_upload_delay_leaves_full_time_for_response_headers(self):
        original_prepare = bridge.prepare_assets

        def prepare(*args):
            time.sleep(.35)
            original_prepare(*args)

        with patch.object(bridge, 'prepare_assets', prepare), patch.object(bridge, 'HEADER_WAIT', .30):
            status, request_id, body = self.request()
        self.assertEqual((status, request_id, body), (200, 'test-wire-responses', FIRST + LATER))
        self.assertEqual(self.upstream_sends, [self.expected])
        event, = self.bridge_events
        self.assertGreaterEqual(event['pre_submission_seconds'], .35)
        self.assertGreater(event['headers_seconds'], .30)

    def test_tunnel_unavailable_before_attempt_recovers_without_duplicate_post(self):
        self.expected = b'{"input":[],"stream":true}'
        original_exchange = bridge.exchange
        attempts = []

        def intermittent(method, path, headers, body=None, timeout=8):
            if path == '/health':
                attempts.append(method)
                if len(attempts) <= 2:
                    raise ConnectionRefusedError('Tunnel temporarily down')
            return original_exchange(method, path, headers, body, timeout)

        with patch.object(bridge, 'exchange', intermittent):
            status, request_id, body = self.request()
        self.assertEqual((status, request_id, body), (200, 'test-wire-responses', FIRST + LATER))
        self.assertEqual(attempts, ['GET', 'GET', 'GET'])
        self.assertEqual(self.upstream_sends, [self.expected])
        self.assertEqual(self.bridge_events[0]['health_retries'], 2)

    def test_persistent_pre_submission_outage_has_zero_posts(self):
        self.expected = b'{"input":[],"stream":true}'
        methods = []

        def unreachable(method, path, headers, body=None, timeout=8):
            methods.append(method)
            raise TimeoutError('Tunnel unavailable')

        with patch.object(bridge, 'exchange', unreachable), patch.object(bridge, 'PRE_SUBMISSION_WAIT', .20):
            status, _, _ = self.request()
        self.assertEqual(status, 502)
        self.assertGreater(len(methods), 1)
        self.assertEqual(set(methods), {'GET'})
        self.assertEqual(self.upstream_sends, [])

    def test_job_lookup_authentication_and_exact_offset(self):
        from media_transport import pack
        wire,_ = pack(b'{"input":[],"stream":true}')
        c = http.client.HTTPConnection('127.0.0.1',self.local.server_port,timeout=4)
        path = '/relay-jobs/' + '1' * 32
        try:
            c.request('POST',path,wire,headers={'Authorization':fixtures.AUTH})
            self.assertEqual(c.getresponse().status,202)
            c.close()
            c.request('GET',path+'?offset=0',headers={'Authorization':'Bearer different-test-auth'})
            self.assertEqual(c.getresponse().status,404)
            c.close()
            c.request('GET',path+'?offset=999999',headers={'Authorization':fixtures.AUTH})
            self.assertEqual(c.getresponse().status,409)
        finally:
            c.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
