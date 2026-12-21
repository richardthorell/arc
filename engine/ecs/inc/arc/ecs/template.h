#pragma once

#include <arc/ecs/command_buffer.h>

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace arc::ecs
{

/** Deferred handles are valid only for the command recording that created them.
 * Resolve against that flush result before retaining runtime entity handles. */
struct deferred_template_instance
{
    deferred_entity root;
    std::vector<std::pair<entity_guid, deferred_entity>> entities;

    [[nodiscard]] deferred_entity find(entity_guid local_id) const noexcept
    {
        if (!local_id.valid()) return {};
        for (const auto& [id, value] : entities)
            if (id == local_id) return value;
        return {};
    }
};

class entity_template
{
public:
    struct component_factory
    {
        component_type_id type{};
        std::function<void(entity_command_buffer&, entity_target)> construct{};
        std::vector<entity_guid> references{};
        std::function<void(entity_command_buffer&, entity_target, std::span<const entity_target>)>
            construct_references{};
    };

    std::string name;
    entity_guid local_id{};
    std::vector<component_factory> components;
    std::vector<entity_template> children;

    deferred_entity instantiate(entity_command_buffer& commands, entity_target parent = entity{}) const
    {
        return instantiate_instance(commands, parent).root;
    }

    /** Snapshot component defaults into deferred commands. Child references
     * resolve within this instance, even when several instances share a flush.
     * Asset handles inside defaults are copied, not their immutable resources.
     * Invalid local identities fail before any commands are recorded. */
    [[nodiscard]] deferred_template_instance instantiate_instance(entity_command_buffer& commands,
                                                                  entity_target parent = entity{}) const
    {
        struct node
        {
            const entity_template* source{};
            std::size_t parent{};
        };
        std::vector<node> nodes{{this, 0}};
        for (std::size_t index = 0; index < nodes.size(); ++index)
            for (const auto& child : nodes[index].source->children)
                nodes.push_back({&child, index});
        std::unordered_map<entity_guid, std::size_t, entity_guid_hash> identities;
        for (std::size_t index = 0; index < nodes.size(); ++index)
        {
            const auto id = nodes[index].source->local_id;
            if (id.valid() && !identities.emplace(id, index).second)
                throw std::invalid_argument("template contains duplicate local identities");
        }
        for (const auto& value : nodes)
            for (const auto& component : value.source->components)
                for (const auto reference : component.references)
                    if (!identities.contains(reference))
                        throw std::invalid_argument("template component references an unknown local identity");

        deferred_template_instance result;
        result.entities.reserve(nodes.size());
        for (const auto& value : nodes)
            result.entities.push_back({value.source->local_id, commands.create()});
        result.root = result.entities.front().second;
        for (std::size_t index = 0; index < nodes.size(); ++index)
        {
            const auto target = result.entities[index].second;
            for (const component_factory& component : nodes[index].source->components)
            {
                if (component.construct) component.construct(commands, target);
                if (component.construct_references)
                {
                    std::vector<entity_target> references;
                    references.reserve(component.references.size());
                    for (const auto reference : component.references)
                        references.emplace_back(result.entities[identities.at(reference)].second);
                    component.construct_references(commands, target, references);
                }
            }
            commands.reparent(target, index == 0 ? parent : entity_target(result.entities[nodes[index].parent].second));
        }
        return result;
    }
};

class entity_template_builder
{
public:
    explicit entity_template_builder(std::string name = {})
    {
        value_.name = std::move(name);
    }

    entity_template_builder& id(entity_guid value)
    {
        value_.local_id = value;
        return *this;
    }

    template <class T> entity_template_builder& component(T value = {})
    {
        value_.components.push_back({component_type<T>(), [value = std::move(value)](entity_command_buffer& commands,
                                                                                     entity_target target) mutable
                                     { commands.add<T>(target, value); }});
        return *this;
    }

    /** Factory receives the resolved handles corresponding to references in
     * their declared order. Keep referenced assets immutable and shared. */
    template <class T, class Function>
    entity_template_builder& component_with_references(std::span<const entity_guid> references, Function function)
    {
        value_.components.push_back({.type = component_type<T>(),
                                     .references = {references.begin(), references.end()},
                                     .construct_references = [function = std::move(function)](
                                                                 entity_command_buffer& commands, entity_target target,
                                                                 std::span<const entity_target> entities)
                                     { commands.add_with_references<T>(target, entities, function); }});
        return *this;
    }

    entity_template_builder& child(entity_template child)
    {
        value_.children.push_back(std::move(child));
        return *this;
    }

    entity_template build()
    {
        return std::move(value_);
    }

private:
    entity_template value_;
};

} // namespace arc::ecs
