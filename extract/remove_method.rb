require "prism"

# Prints the line range of one method so the caller can cut exactly the def, nothing around it.
file, wanted = ARGV
abort("usage: remove_method.rb <file> <Owner#name|Owner.name>") unless file && wanted

def const_name(node)
  node.respond_to?(:full_name) ? node.full_name : node.name.to_s
end

def walk(node, namespace)
  case node
  when Prism::ModuleNode, Prism::ClassNode
    name = [ namespace, const_name(node.constant_path) ].compact.join("::")
    node.compact_child_nodes.each { |child| walk(child, name) }
    return
  when Prism::DefNode
    separator = node.receiver.is_a?(Prism::SelfNode) ? "." : "#"
    if "#{namespace}#{separator}#{node.name}" == ARGV[1]
      # The one-line "why" comment above a method belongs to it and leaves with it.
      first = node.location.leading_comments.map { |c| c.location.start_line }.min || node.location.start_line
      puts "#{first} #{node.location.end_line}"
      exit 0
    end
  end
  node.compact_child_nodes.each { |child| walk(child, namespace) }
end

result = Prism.parse_file(file)
abort("#{file} does not parse") unless result.success?
result.attach_comments!
walk(result.value, nil)
abort("#{wanted} not found in #{file}")
