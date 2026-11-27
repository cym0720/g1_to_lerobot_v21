import logging
import time
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(5)

    @override
    def infer(self, obs: Dict, *, timeout: Optional[float] = None) -> Dict:  # noqa: UP006
        if self._server_metadata.get("rolling_rtc") is not None and "rolling_rtc" not in obs:
            raise RuntimeError("Rolling checkpoint requires RollingClient; legacy brokers cannot consume it")
        data = self._packer.pack(obs)
        self._ws.send(data)
        try:
            response = self._ws.recv(timeout=timeout)
        except TimeoutError:
            # Never let a late frame become the response to a different request.
            self._ws.close()
            raise
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        # Legacy live sessions are unchanged. A timed-out rolling transport is
        # closed; an explicit safe episode reset can reconnect, not replay.
        if self._ws.state.name != "CLOSED":
            return
        headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
        conn = websockets.sync.client.connect(self._uri, compression=None, max_size=None,
                                              additional_headers=headers, open_timeout=5)
        try:
            metadata = msgpack_numpy.unpackb(conn.recv(timeout=5))
            if metadata.get("rolling_rtc") != self._server_metadata.get("rolling_rtc"):
                raise RuntimeError("server rolling contract changed on reconnect")
        except BaseException:
            conn.close()
            raise
        self._ws, self._server_metadata = conn, metadata
