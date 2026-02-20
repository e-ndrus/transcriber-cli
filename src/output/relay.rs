use std::sync::{Arc, Mutex};

use futures_util::SinkExt;
use tokio::runtime::Runtime;
use tokio_tungstenite::{connect_async, tungstenite::Message};

use super::OutputSink;
use crate::pipeline::transcription::TranscriptionResult;

type WsSender = futures_util::stream::SplitSink<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    Message,
>;

pub struct RelaySink {
    url: String,
    session: String,
    runtime: Option<Runtime>,
    ws_tx: Option<Arc<Mutex<WsSender>>>,
}

impl RelaySink {
    pub fn new(url: &str, session: &str) -> Self {
        Self {
            url: url.to_string(),
            session: session.to_string(),
            runtime: None,
            ws_tx: None,
        }
    }
}

impl OutputSink for RelaySink {
    fn start(&mut self) {
        let rt = Runtime::new().expect("Failed to create tokio runtime for relay");

        let url = self.url.clone();
        let session = self.session.clone();

        let ws_tx = rt.block_on(async {
            let (ws_stream, _) = connect_async(&url)
                .await
                .expect("Failed to connect to relay");

            let (mut write, _read) = futures_util::StreamExt::split(ws_stream);

            // Send join_session message
            let join_msg = serde_json::json!({
                "type": "join_session",
                "session": session,
                "role": "producer",
            });
            write
                .send(Message::Text(join_msg.to_string().into()))
                .await
                .expect("Failed to send join message");

            Arc::new(Mutex::new(write))
        });

        self.ws_tx = Some(ws_tx);
        self.runtime = Some(rt);
    }

    fn write(&mut self, result: &TranscriptionResult) {
        let Some(ref ws_tx) = self.ws_tx else { return };
        let Some(ref rt) = self.runtime else { return };

        let payload = serde_json::json!({
            "type": "segment",
            "text": result.text,
            "start": result.start,
            "end": result.end,
            "language": result.language,
            "source_label": result.source_label,
        });

        let ws_tx = ws_tx.clone();
        rt.block_on(async {
            let mut tx = ws_tx.lock().unwrap();
            let _ = tx.send(Message::Text(payload.to_string().into())).await;
        });
    }

    fn close(&mut self) {
        if let (Some(ref ws_tx), Some(ref rt)) = (&self.ws_tx, &self.runtime) {
            let ws_tx = ws_tx.clone();
            rt.block_on(async {
                let mut tx = ws_tx.lock().unwrap();
                let _ = tx.close().await;
            });
        }
        self.ws_tx = None;
        self.runtime = None;
    }
}
