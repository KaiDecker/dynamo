// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Compiled once per tonic version (see lib.rs): `tonic` and `prost` name that version's crates.

use std::marker::PhantomData;

use bytes::BufMut;
use prost::Message;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::http::uri::PathAndQuery;
use tonic::transport::Channel;
use tonic::{GrpcMethod, Request, Response, Status, Streaming};

use crate::packed_ids::{PackedId, put_packed_ids};

/// Where an engine's generate request keeps the prompt's token ids.
///
/// Implemented on a marker type in the engine's crate, which may not own the request type.
pub trait PromptField: Send + Sync + 'static {
    type Request: Message + Send + Sync + 'static;
    type Id: PackedId;

    /// Keys ([`crate::packed_ids::key`]) of the fields that lead to the ids, outermost first; the
    /// last is the packed field itself.
    const PATH: &'static [u8];

    /// Take the ids out of `request`, when it carries the prompt in that field.
    fn take_ids(request: &mut Self::Request) -> Option<Vec<Self::Id>>;
}

/// Write `request` as prost does, except that the prompt's ids go through `put_packed_ids`.
///
/// The prompt is written last. A protobuf parser accepts fields in any order, so the message is
/// the same; only the position of the prompt in the bytes differs from prost's.
pub fn encode_prompt_request<F: PromptField>(mut request: F::Request, dst: &mut impl BufMut) {
    let ids = F::take_ids(&mut request);
    request.encode_raw(dst);
    if let Some(ids) = ids {
        put_packed_ids(F::PATH, &ids, dst);
    }
}

/// tonic codec for a generate call: `encode_prompt_request` out, prost's decode in.
pub struct PromptCodec<F, Resp>(PhantomData<fn(F) -> Resp>);

impl<F, Resp> Default for PromptCodec<F, Resp> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<F, Resp> Codec for PromptCodec<F, Resp>
where
    F: PromptField,
    Resp: Message + Default + Send + 'static,
{
    type Encode = F::Request;
    type Decode = Resp;
    type Encoder = PromptEncoder<F>;
    type Decoder = PromptDecoder<Resp>;

    fn encoder(&mut self) -> Self::Encoder {
        PromptEncoder(PhantomData)
    }

    fn decoder(&mut self) -> Self::Decoder {
        PromptDecoder(PhantomData)
    }
}

pub struct PromptEncoder<F>(PhantomData<fn(F)>);

impl<F: PromptField> Encoder for PromptEncoder<F> {
    type Item = F::Request;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        encode_prompt_request::<F>(item, dst);
        Ok(())
    }
}

pub struct PromptDecoder<Resp>(PhantomData<fn() -> Resp>);

impl<Resp: Message + Default> Decoder for PromptDecoder<Resp> {
    type Item = Resp;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        Resp::decode(src)
            .map(Some)
            .map_err(|error| Status::internal(error.to_string()))
    }
}

/// Open a server-streaming generate call as tonic's generated client method does, with
/// `PromptCodec` in place of prost's codec. `path` is `/<service>/<method>`.
pub async fn generate_stream<F, Resp>(
    channel: Channel,
    mut request: Request<F::Request>,
    service: &'static str,
    method: &'static str,
    path: &'static str,
) -> Result<Response<Streaming<Resp>>, Status>
where
    F: PromptField,
    Resp: Message + Default + Send + Sync + 'static,
{
    let mut client = tonic::client::Grpc::new(channel)
        .max_decoding_message_size(crate::DEFAULT_MAX_GRPC_MESSAGE_SIZE)
        .max_encoding_message_size(crate::DEFAULT_MAX_GRPC_MESSAGE_SIZE);
    client
        .ready()
        .await
        .map_err(|error| Status::unknown(format!("Service was not ready: {error}")))?;
    request
        .extensions_mut()
        .insert(GrpcMethod::new(service, method));
    client
        .server_streaming(
            request,
            PathAndQuery::from_static(path),
            PromptCodec::<F, Resp>::default(),
        )
        .await
}
