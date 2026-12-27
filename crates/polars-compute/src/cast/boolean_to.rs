use polars_arrow::array::{Array, BooleanArray, PrimitiveArray};
use polars_arrow::types::NativeType;
use polars_error::PolarsResult;

use super::{ArrayFromIter, BinaryViewArray, Utf8ViewArray};

pub(super) fn boolean_to_primitive_dyn<T>(array: &dyn Array) -> PolarsResult<Box<dyn Array>>
where
    T: NativeType + num_traits::One,
{
    let array = array.as_any().downcast_ref().unwrap();
    Ok(Box::new(boolean_to_primitive::<T>(array)))
}

/// Casts the [`BooleanArray`] to a [`PrimitiveArray`].
pub fn boolean_to_primitive<T>(from: &BooleanArray) -> PrimitiveArray<T>
where
    T: NativeType + num_traits::One,
{
    const BITS: usize = u64::BITS as usize;

    let mut values = vec![T::default(); from.len()];
    let mut parts = values.chunks_mut(BITS);
    let mut words = from.values().fast_iter_u64();
    let write = |values: &mut [T], word: u64| {
        for (i, value) in values.iter_mut().enumerate() {
            *value = if (word >> i) & 1 != 0 {
                T::one()
            } else {
                T::default()
            };
        }
    };
    for (word, values) in (&mut words).zip(&mut parts) {
        let values: &mut [T; BITS] = values.try_into().unwrap();
        write(values, word);
    }
    let (rest, _) = words.remainder();
    for (values, word) in parts.zip(rest) {
        write(values, word);
    }

    PrimitiveArray::<T>::new(T::PRIMITIVE.into(), values.into(), from.validity().cloned())
}

pub fn boolean_to_utf8view(from: &BooleanArray) -> Utf8ViewArray {
    unsafe { boolean_to_binaryview(from).to_utf8view_unchecked() }
}

pub(super) fn boolean_to_utf8view_dyn(array: &dyn Array) -> PolarsResult<Box<dyn Array>> {
    let array = array.as_any().downcast_ref().unwrap();
    Ok(boolean_to_utf8view(array).boxed())
}

/// Casts the [`BooleanArray`] to a [`BinaryArray`], casting trues to `"1"` and falses to `"0"`
pub fn boolean_to_binaryview(from: &BooleanArray) -> BinaryViewArray {
    let iter = from.iter().map(|opt_b| match opt_b {
        Some(true) => Some("true".as_bytes()),
        Some(false) => Some("false".as_bytes()),
        None => None,
    });
    BinaryViewArray::arr_from_iter_trusted(iter)
}

pub(super) fn boolean_to_binaryview_dyn(array: &dyn Array) -> PolarsResult<Box<dyn Array>> {
    let array = array.as_any().downcast_ref().unwrap();
    Ok(boolean_to_binaryview(array).boxed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boolean_to_primitive() {
        let array = BooleanArray::from_iter((0..400).map(|i| (i % 11 != 0).then_some(i % 3 == 0)));
        for offset in [0, 1, 7, 64, 100] {
            for len in [0, 1, 63, 64, 65, 127, 128, 129, 192, 300] {
                let array = array.clone().sliced(offset, len);
                let expected = array.iter().map(|v| v.map(i64::from));
                assert_eq!(
                    boolean_to_primitive::<i64>(&array),
                    PrimitiveArray::from_iter(expected)
                );
                let expected = array.values().iter().map(|v| v as u8 as f32);
                let values = boolean_to_primitive::<f32>(&array);
                assert!(values.values().iter().copied().eq(expected));
            }
        }
    }
}
