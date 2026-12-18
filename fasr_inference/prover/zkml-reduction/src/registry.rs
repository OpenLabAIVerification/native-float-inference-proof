use std::any::{Any, TypeId};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

pub struct Registry {
    head: AtomicPtr<Node>,
}

struct Node {
    key: (TypeId, TypeId),
    value: &'static (dyn Any + Send + Sync),
    next: *const Node,
}

impl Registry {
    pub const fn new() -> Self {
        Registry { head: AtomicPtr::new(ptr::null_mut()) }
    }

    /// Returns the table for `key`, building (and leaking) it on first use.
    /// `build` MUST be a pure function of `key`: racing builders are not
    /// deduplicated, so distinct results for the same key would make the
    /// winning copy depend on scheduling.
    pub fn get_or_build<V: Any + Send + Sync>(
        &self,
        key: (TypeId, TypeId),
        build: impl FnOnce() -> V,
    ) -> &'static V {
        let mut cur = self.head.load(Ordering::Acquire) as *const Node;
        while let Some(node) = unsafe { cur.as_ref() } {
            if node.key == key {
                return node.value.downcast_ref::<V>().expect("registry value type");
            }
            cur = node.next;
        }

        let value: &'static V = Box::leak(Box::new(build()));
        let node = Box::into_raw(Box::new(Node { key, value, next: ptr::null() }));
        loop {
            let head = self.head.load(Ordering::Acquire);
            unsafe { (*node).next = head };
            if self
                .head
                .compare_exchange(head, node, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return value;
            }
        }
    }
}
