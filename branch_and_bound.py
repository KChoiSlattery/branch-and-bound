import numpy as np
from tqdm import tqdm


def branch_and_bound(
    objective,
    branch,
    bound,
    is_endpoint,
    initial_queue=[[]],
    initial_upper_bound=np.inf,
    breadth_first=True,
    objective_kw={},
    branch_kw={},
    is_endpoint_kw={},
    bound_kw={},
    total=None,
    show=False,
    count_pruned_endpoints=None,
    count_pruned_endpoints_kw={},
    atol=1e-12,
    **kwargs
):
    # Initialize queue
    queue = initial_queue

    # Initialize held values
    current_upper_bound = initial_upper_bound
    best_value = np.inf
    best_solutions = []

    # Set up progress bar
    pbar = tqdm(total=total, disable=not show)
    pbar.n = 0

    while len(queue) > 0:
        # Take a node off the queue
        parent = queue.pop(0)

        # Generate child nodes from parent
        children = branch(parent, **branch_kw, **kwargs)

        for child in children:

            if is_endpoint(child, **is_endpoint_kw, **kwargs):
                value = objective(child, **objective_kw, **kwargs)

                if np.abs(value - best_value) <= atol:
                    # Equality check allows for multiple optimal solutions
                    best_solutions.append(child)

                elif value < best_value:
                    best_solutions = [child]
                    best_value = value

                pbar.n += 1
                pbar.refresh()
            else:
                lower_bound, upper_bound = bound(child, **bound_kw, **kwargs)
                # print(child)
                # print("    ", upper_bound)
                # print("    ", lower_bound)

                if upper_bound <= current_upper_bound:
                    current_upper_bound = upper_bound

                if lower_bound <= current_upper_bound:
                    if breadth_first:
                        queue.append(child)
                    else:
                        queue.insert(0, child)

                else:
                    # Prune this node; do not add it to the queue
                    # print("    pruned")
                    if show:
                        # Update progress bar
                        if count_pruned_endpoints == None:
                            raise ValueError(
                                "If show=True, count_pruned_endpoints must not be None."
                            )
                        # Determine number of children belonging to this node
                        children_pruned = count_pruned_endpoints(
                            child, **count_pruned_endpoints_kw, **kwargs
                        )
                        pbar.n += children_pruned
                        pbar.refresh()

    return best_solutions, best_value
