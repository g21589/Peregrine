//! Plans for functions that compare the keys of each row with those of all others, such as
//! `is_duplicated` and `unique`.

use std::sync::Arc;

use polars_core::prelude::DataType;
use polars_core::schema::Schema;
use polars_utils::pl_str::PlSmallStr;
use slotmap::DenseSlotMap;

use super::{PhysNode, PhysNodeKey, PhysNodeKind, PhysStream};
use crate::nodes::group_by_choice::{PARTITIONED, STREAMING};
use crate::nodes::partitioned_distinct::{DistinctOutput, KeptRow};

/// Whether the columns of `input` can be stored in partitions.
pub fn can_partition(input: PhysStream, phys_sm: &DenseSlotMap<PhysNodeKey, PhysNode>) -> bool {
    let schema = input.output_schema(phys_sm);
    !schema.iter_values().any(|dtype| dtype.contains_objects())
}

/// Sends all rows of `input` either to the first or to the second stream: to the first if they have
/// few distinct keys, so that a table of these takes little memory.
pub fn build_choice_by_keys(
    input: PhysStream,
    keys: Vec<PlSmallStr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> (PhysStream, PhysStream) {
    let schema = input.output_schema(phys_sm).clone();
    let choice = phys_sm.insert(PhysNode::new_multi_output(
        [schema.clone(), schema].into_iter().collect(),
        PhysNodeKind::GroupByChoice {
            input,
            keys,
            num_states: 0,
            unique_columns: Vec::new(),
            is_order_sensitive: true,
            max_rows: None,
        },
    ));
    (
        PhysStream::new(choice, STREAMING),
        PhysStream::new(choice, PARTITIONED),
    )
}

/// Returns the columns `output_columns` of `input`, and the column `name` that tells which rows
/// are kept of those with the same keys. If `is_negated`, it tells which are not.
///
/// Stores the rows, see [`can_partition`].
pub fn build_distinct_mask_stream(
    input: PhysStream,
    keys: Vec<PlSmallStr>,
    output_columns: &[PlSmallStr],
    name: PlSmallStr,
    keep: KeptRow,
    is_negated: bool,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let input_schema = input.output_schema(phys_sm);
    let mut output_schema: Schema = output_columns
        .iter()
        .map(|name| (name.clone(), input_schema.get(name).unwrap().clone()))
        .collect();
    output_schema.insert(name.clone(), DataType::Boolean);
    PhysStream::first(phys_sm.insert(PhysNode::new(
        Arc::new(output_schema),
        PhysNodeKind::PartitionedDistinct {
            input,
            keys,
            output: DistinctOutput::Mask {
                name,
                keep,
                is_negated,
            },
        },
    )))
}

/// Returns the columns `output_columns` of `input`, and the column `name` that tells which rows
/// are the first with their keys.
#[cfg(feature = "is_first_distinct")]
pub fn build_first_distinct_stream(
    input: PhysStream,
    keys: Vec<PlSmallStr>,
    output_columns: &[PlSmallStr],
    name: PlSmallStr,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    if !can_partition(input, phys_sm) {
        return build_first_distinct_stream_of_few_keys(input, keys, output_columns, name, phys_sm);
    }
    let (few_keys, many_keys) = build_choice_by_keys(input, keys.clone(), phys_sm);
    let streaming = build_first_distinct_stream_of_few_keys(
        few_keys,
        keys.clone(),
        output_columns,
        name.clone(),
        phys_sm,
    );
    let partitioned = build_distinct_mask_stream(
        many_keys,
        keys,
        output_columns,
        name,
        KeptRow::First,
        false,
        phys_sm,
    );
    build_union_of_choice(streaming, partitioned, phys_sm)
}

/// As [`build_first_distinct_stream`], but keeps a table of all distinct keys instead of the rows.
#[cfg(feature = "is_first_distinct")]
pub fn build_first_distinct_stream_of_few_keys(
    input: PhysStream,
    keys: Vec<PlSmallStr>,
    output_columns: &[PlSmallStr],
    name: PlSmallStr,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let mut schema = input.output_schema(phys_sm).as_ref().clone();
    schema.insert(name.clone(), DataType::Boolean);
    let columns = output_columns.iter().chain([&name]).cloned().collect();
    let kind = PhysNodeKind::IsFirstDistinct {
        input,
        out_name: name,
        columns: keys,
    };
    let stream = PhysStream::first(phys_sm.insert(PhysNode::new(Arc::new(schema), kind)));
    build_projection(stream, columns, phys_sm)
}

/// The rows of two streams of which one has no rows.
pub fn build_union_of_choice(
    streaming: PhysStream,
    partitioned: PhysStream,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let output_schema = partitioned.output_schema(phys_sm).clone();
    debug_assert_eq!(&output_schema, streaming.output_schema(phys_sm));
    let inputs = vec![streaming, partitioned];
    let kind = PhysNodeKind::OrderedUnion { inputs };
    PhysStream::first(phys_sm.insert(PhysNode::new(output_schema, kind)))
}

#[cfg(feature = "is_first_distinct")]
fn build_projection(
    input: PhysStream,
    columns: Vec<PlSmallStr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let schema = input.output_schema(phys_sm);
    if schema.iter_names().eq(&columns) {
        return input;
    }
    let output_schema = Arc::new(schema.try_project(&columns).unwrap());
    let kind = PhysNodeKind::SimpleProjection {
        input,
        columns: columns
            .into_iter()
            .map(|name| (name.clone(), name))
            .collect(),
    };
    PhysStream::first(phys_sm.insert(PhysNode::new(output_schema, kind)))
}
